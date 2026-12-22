"""Protocol and integration checks using real offline calibration and HNSW."""
import importlib
import inspect
from pathlib import Path
import unittest
from unittest.mock import patch

import faiss
import numpy as np
from examples import demo
from prisma.atlas import AtlasConfig, AtlasNode, assign_regions, atlas_leaves, build_atlas
from prisma.certification import assert_disjoint_pools, certify_atlas, cp_lower, cp_upper
from prisma.index import BudgetAwareHNSWCorpusIndex, FullANNOnlyView
from prisma.metrics import local_geometry_margin, strict_top10_containment, strict_top10_rate
from prisma.privacy import PrivacyOperatingPoint, angular_uncertainty_quantile, gaussian_release
from prisma.retrieval import CandidateEndpoint, FrozenBucketServer, fixed_budget_merge
from prisma import reranking
from prisma.reranking import client_query, rerank_candidates
from prisma.routing import RoutingConfig, calibrate_routing, route
from prisma.utils import normalize_rows, normalize_vector


def frozen_tree(node):
    """Represent topology, representatives and buckets without certification fields."""
    return (node.node_id, node.representative.tobytes(), node.bucket, tuple(frozen_tree(c) for c in node.children or ()))


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        faiss.omp_set_num_threads(1)
        cls.config = demo.load_config()
        cls.corpus, cls.pools, cls.ids = demo.prepare_synthetic(cls.config)
        cls.server, cls.profile = demo.offline(cls.config, cls.corpus, cls.pools)
        cls.point = PrivacyOperatingPoint(**cls.config['privacy'])

    def test_01_public_modules_import(self):
        for name in ['atlas', 'privacy', 'certification', 'routing', 'retrieval', 'reranking', 'index', 'metrics', 'utils']:
            module = importlib.import_module('prisma.' + name)
            self.assertTrue(Path(module.__file__).resolve().is_relative_to(Path(demo.__file__).resolve().parents[1] / 'prisma'))

    def test_02_single_gaussian_draw_and_parameters(self):
        class FixedNoise:
            calls = 0
            def normal(self, loc, scale, size):
                self.calls += 1
                self.arguments = (loc, scale, size)
                return np.array([0.1, -0.2, 0.3])
        rng = FixedNoise()
        q = np.array([1., 0., 0.])
        result = gaussian_release(q, self.point, rng)
        np.testing.assert_array_equal(result, normalize_vector(q + [0.1, -0.2, 0.3]))
        self.assertEqual(rng.calls, 1)
        self.assertEqual(rng.arguments, (0., self.point.sigma, (3,)))
        self.assertEqual(self.point.sigma_squared, 2 * (1 - np.cos(.1)) / 8)

    def test_03_independent_role_pools(self):
        assert_disjoint_pools(*(self.ids[r] for r in ['A_str', 'A_cal', 'A_route', 'test']))
        with self.assertRaises(ValueError):
            assert_disjoint_pools([1], [1], [2], [3])
        rows = [row.tobytes() for pool in self.pools.values() for row in pool]
        self.assertEqual(len(rows), len(set(rows)))

    def test_04_atlas_and_independent_certification(self):
        tree = self.server.root
        before = frozen_tree(tree)
        a = self.config['atlas']
        c = self.config['certification']
        leaves = certify_atlas(tree, self.pools['A_cal'], demo.plaintext_top10(self.pools['A_cal'], self.corpus), delta_cov=c['delta_cov'], eta_atlas=c['eta_atlas'])
        self.assertEqual(before, frozen_tree(tree))
        self.assertTrue(any(leaf.certified for leaf in leaves))
        for leaf in leaves:
            self.assertEqual(len(leaf.bucket), a['bucket_size'])
            self.assertEqual(len(set(leaf.bucket)), a['bucket_size'])
            lower = cp_lower(leaf.calibration_successes, leaf.calibration_count, c['eta_atlas'] / len(leaves))
            self.assertEqual(leaf.coverage_lower, lower)
            self.assertEqual(leaf.certified, lower >= 1 - c['delta_cov'])
        self.assertEqual(cp_lower(0, 0, .05), 0)
        self.assertEqual(cp_upper(0, 0, .05), 1)
        self.assertAlmostEqual(cp_lower(10, 10, .05), .05 ** .1)
        self.assertAlmostEqual(cp_upper(0, 10, .05), 1 - .05 ** .1)

    def test_05_route_shortlists_h_and_selects_p_by_profile_score(self):
        near = AtlasNode('near', np.array([1., 0.]), certified=True)
        compatible = AtlasNode('compatible', normalize_vector([1., 1.]), certified=True)
        leaves = [near, compatible]
        config = RoutingConfig(2, 1)
        radii = {'near': 0.1, 'compatible': 1.0}
        def search(y, count):
            self.assertEqual(count, 2)
            return leaves
        self.assertEqual(route([1., 0.], leaves, radii, config, search), [compatible])
        with self.assertRaises(ValueError):
            route([1., 0.], leaves, radii, config, lambda y, h: [near, near])

    def test_06_calibration_risk_and_global_disable(self):
        source = AtlasNode('source', np.array([1., 0.]), bucket=(0, 1), certified=True)
        other = AtlasNode('other', np.array([-1., 0.]), bucket=(2, 3), certified=True)
        inactive = AtlasNode('inactive', np.array([0., 1.]))
        root = AtlasNode('root', np.array([1., 0.]), children=(source, other, inactive))
        rows = np.stack([source.representative] * 32 + [inactive.representative] * 16)
        family = [RoutingConfig(1, 1), RoutingConfig(2, 1)]
        radii = {'source': 0., 'other': 0.}
        options = dict(eta_route=.05, delta_route=.2, fixed_response_budget=4,
                       direct_reserve=2, bucket_size=2,
                       representative_search=lambda y, h: [other, source][:h], cost_order=family)
        with patch('prisma.routing.gaussian_release', side_effect=lambda q, *_: q) as release:
            selected, risks = calibrate_routing(root, rows, self.point, radii, family, **options)
            self.assertEqual(release.call_count, 32)
            self.assertEqual(selected, family[1])
            self.assertEqual(risks[family[0]], 1.)
            self.assertEqual(risks[family[1]], cp_upper(0, 32, .025))
            selected, risks = calibrate_routing(root, rows[:1], self.point, radii, family, **options)
        self.assertIsNone(selected)
        self.assertEqual(risks[family[1]], cp_upper(0, 1, .025))

        class ANN:
            def search(self, y, k):
                return list(range(4, 4 + k))
        for query in (source.representative, inactive.representative):
            service = FrozenBucketServer(root, radii, selected, ANN(), fixed_response_budget=4, direct_reserve=2)
            self.assertEqual(service.retrieve_with_details(query), ([4, 5, 6, 7], [], 4))
        enabled = FrozenBucketServer(root, radii, family[0], ANN(), fixed_response_budget=4, direct_reserve=2)
        self.assertEqual(len(enabled.select(inactive.representative)), 1)

    def test_07_fixed_budget_complete_buckets(self):
        q = self.server.certified[0].representative
        ids, leaves, requested = self.server.retrieve_with_details(q)
        self.assertTrue(leaves)
        self.assertEqual(len(ids), 1600)
        self.assertEqual(len(set(ids)), 1600)
        self.assertEqual(requested, 1600)
        for leaf in leaves:
            self.assertTrue(set(leaf.bucket) <= set(ids))
        with self.assertRaises(ValueError):
            fixed_budget_merge([[0, 1, 2]], [3, 4, 5], fixed_response_budget=4, direct_reserve=2)
        with self.assertRaises(ValueError):
            fixed_budget_merge([], [0, 0], fixed_response_budget=2, direct_reserve=0)

    def test_08_targeted_filtered_ann_completion(self):
        underlying = self.server.ann.ann
        filtered_server = FrozenBucketServer(self.server.root, self.server.radii, self.server.config, underlying, fixed_response_budget=1600, direct_reserve=256, representative_search=self.server.representative_search)
        ids, leaves, count = filtered_server.retrieve_with_details(self.server.certified[0].representative)
        self.assertTrue(leaves)
        self.assertEqual(count, 256)
        self.assertEqual(ids[:1344], list(leaves[0].bucket))
        self.assertFalse(set(ids[1344:]) & set(leaves[0].bucket))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(underlying._parameters(1600).efSearch, 1600)
        self.assertEqual(underlying._parameters(256, tuple(leaves[0].bucket)).efSearch, 256)

    def test_09_ann_failure_is_not_padded(self):
        class BrokenIndex:
            ntotal, d = 20, 2
            def search(self, values, count, params):
                return np.zeros((1, count)), np.full((1, count), -1, dtype='i8')
        ann = BudgetAwareHNSWCorpusIndex(BrokenIndex(), 20, [], full_depth=256, filtered_depth=128)
        with self.assertRaises(RuntimeError):
            ann.search([1., 0.], 10)

    def test_10_candidate_only_client_and_reranking(self):
        q = self.pools['test'][0]
        seen = []
        endpoint = CandidateEndpoint(self.server, self.corpus)
        def request(frame):
            seen.append(frame)
            self.assertIsInstance(frame, bytes)
            self.assertEqual(len(frame), 4 * len(q))
            self.assertNotEqual(frame, q.astype('<f4').tobytes())
            return endpoint(frame)
        with patch.object(reranking, 'gaussian_release', wraps=gaussian_release) as release:
            top, ids = client_query(q, self.point, np.random.default_rng(23), request)
            self.assertEqual(release.call_count, 1)
        self.assertEqual(len(seen), 1)
        expected = sorted(ids, key=lambda i: (-np.dot(normalize_vector(self.corpus[i]), normalize_vector(q)), i))[:10]
        self.assertEqual(top, expected)
        self.assertEqual(rerank_candidates([1., 0.], [9, 2], [[1., 0.], [1., 0.]], k=2), [2, 9])
        self.assertEqual(rerank_candidates([1., 0.], [2, 4], [[10., 20.], [1., 0.]], k=1), [4])
        self.assertEqual(set(inspect.signature(rerank_candidates).parameters), {'original_query', 'candidate_ids', 'candidate_vectors', 'k'})

    def test_11_strict_complete_top10_metric(self):
        truth = list(range(10))
        self.assertTrue(strict_top10_containment(truth, list(range(20))))
        self.assertFalse(strict_top10_containment(truth, list(range(9))))
        self.assertEqual(strict_top10_rate([truth, truth], [truth, list(range(9))]), .5)
        with self.assertRaises(ValueError):
            strict_top10_containment([0] * 10, truth)

    def test_12_full_online_session(self):
        endpoint = CandidateEndpoint(self.server, self.corpus)
        rng = np.random.default_rng(self.config['seed'] + 14)
        responses = []
        self.assertIsNotNone(self.server.config)
        for query in self.pools['test']:
            top10, ids = client_query(query, self.point, rng, endpoint)
            self.assertEqual(len(ids), 1600)
            self.assertEqual(len(set(ids)), 1600)
            self.assertEqual(len(top10), 10)
            self.assertTrue(set(top10) <= set(ids))
            responses.append(ids)
            self.assertTrue(any(set(leaf.bucket) <= set(ids) for leaf in self.server.certified))
        self.assertEqual(len(responses), self.config['synthetic']['test_queries'])
        rate = strict_top10_rate(demo.plaintext_top10(self.pools['test'], self.corpus), responses)
        self.assertTrue(0 <= rate <= 1)

    def test_13_local_geometry_definition(self):
        values = normalize_rows(np.eye(12) + .01)
        q = values[0]
        scores = np.sort(values @ q)[::-1]
        expected = (np.arccos(np.clip(scores[10], -1, 1)) - np.arccos(np.clip(scores[9], -1, 1))) / 2
        self.assertAlmostEqual(local_geometry_margin(q, values, bucket_size=11), expected)

    def test_14_spherical_initialization_and_coverage_refinement(self):
        queries = normalize_rows([[1., 0.], [1., .1], [1., .2],
                                  [-1., 0.], [-1., .1], [-1., .2]])
        labels = [[0], [1], [0], [3], [4], [3]]
        for regions, support, expected in ((1, 2, 2), (1, 4, 1), (2, 4, 2)):
            config = AtlasConfig(k=1, bucket_size=2, initial_regions=regions, min_split_support=support)
            tree = build_atlas(queries, labels, queries, np.arange(6), config)
            leaves = atlas_leaves(tree)
            self.assertEqual(len(leaves), expected)
            if expected == 2:
                self.assertEqual({leaf.bucket for leaf in leaves}, {(0, 1), (3, 4)})
                self.assertEqual({leaf.structure_indices for leaf in leaves}, {(0, 1, 2), (3, 4, 5)})
                self.assertTrue(all(leaf.structural_coverage == 1 for leaf in leaves))

    def test_15_projected_gaussian_angular_radius(self):
        from scipy.stats import norm
        point = PrivacyOperatingPoint(2., np.pi / 2, .25)
        self.assertAlmostEqual(angular_uncertainty_quantile(8, point, norm.cdf(-1 / point.sigma)),
                               np.pi / 2, places=10)
        self.assertGreater(angular_uncertainty_quantile(8, point, .01), np.pi / 2)


if __name__ == '__main__':
    unittest.main()

