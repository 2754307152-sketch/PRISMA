"""Run offline preparation and a candidate-only private retrieval session."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

# Resolve only this checkout; no experimental project is on the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import faiss
import numpy as np
import yaml
from prisma.atlas import AtlasConfig, atlas_leaves, assign_regions, build_atlas
from prisma.certification import assert_disjoint_pools, certify_atlas, end_to_end_certificate
from prisma.index import BudgetAwareHNSWCorpusIndex, FullANNOnlyView, FaissHNSWRepresentativeIndex, build_corpus_hnsw
from prisma.metrics import local_geometry_margin, strict_top10_rate
from prisma.privacy import PrivacyOperatingPoint
from prisma.retrieval import CandidateEndpoint, FrozenBucketServer
from prisma.reranking import client_query
from prisma.routing import RoutingConfig, calibrate_routing, profile_radii
from prisma.utils import normalize_rows, normalize_vector


def load_config(path=None):
    """Read the portable demonstration configuration."""
    path = path or Path(__file__).resolve().parents[1] / 'configs/default.yaml'
    with Path(path).open(encoding='utf-8-sig') as handle:
        return yaml.safe_load(handle)


def prepare_synthetic(config):
    """Draw independent role pools from one fixed, disclosed synthetic mixture."""
    options = config['synthetic']
    rng = np.random.default_rng(config['seed'])
    dimension = options['dimension']
    centers = normalize_rows(rng.normal(size=(options['topics'], dimension)))
    recurring = np.concatenate([
        center + options['document_noise'] * rng.normal(size=(options['documents_per_topic'], dimension))
        for center in centers
    ])
    remainder = options['corpus_size'] - len(recurring)
    if remainder < 0:
        raise ValueError('topic document count exceeds corpus size')
    corpus = normalize_rows(np.vstack([recurring, rng.normal(size=(remainder, dimension))])).astype('f4')
    pools, role_ids = {}, {}
    offset = 0
    for role, key in [('A_str', 'structure_queries'), ('A_cal', 'calibration_queries'), ('A_route', 'routing_queries'), ('test', 'test_queries')]:
        count = options[key]
        # Every draw is retained. No query is selected using retrieval outcomes.
        is_recurring = rng.random(count) < options['recurring_probability']
        topic = rng.integers(len(centers), size=count)
        values = rng.normal(size=(count, dimension))
        values[is_recurring] = centers[topic[is_recurring]] + options['query_noise'] * rng.normal(size=(int(is_recurring.sum()), dimension))
        pools[role] = normalize_rows(values).astype('f4')
        role_ids[role] = list(range(offset, offset + count))
        offset += count
    assert_disjoint_pools(*(role_ids[role] for role in ['A_str', 'A_cal', 'A_route', 'test']))
    # Continuous independent draws should also have distinct serving vectors.
    all_vectors = [row.tobytes() for values in pools.values() for row in values]
    if len(set(all_vectors)) != len(all_vectors):
        raise ValueError('synthetic roles contain equal vectors')
    return corpus, pools, role_ids


def plaintext_top10(queries, corpus):
    """Offline evaluator truth, with stable corpus-row tie breaking."""
    documents = normalize_rows(corpus)
    return [np.argsort(-(documents @ normalize_vector(query)), kind='stable')[:10]
            for query in queries]


def offline(config, corpus, pools):
    """Build, freeze, independently certify, and calibrate a deployment."""
    point = PrivacyOperatingPoint(**config['privacy'])
    if config['atlas']['k'] != 10:
        raise ValueError('the demonstration reports strict Top-10; set atlas.k to 10')
    atlas_config = AtlasConfig(seed=config['seed'], **config['atlas'])
    tree = build_atlas(pools['A_str'], plaintext_top10(pools['A_str'], corpus), corpus, np.arange(len(corpus)), atlas_config)
    risk = config["certification"]
    certify_atlas(
        tree, pools["A_cal"], plaintext_top10(pools["A_cal"], corpus),
        delta_cov=risk["delta_cov"], eta_atlas=risk["eta_atlas"],
    )
    active = [leaf for leaf in atlas_leaves(tree) if leaf.certified]
    routing = config["routing"]
    budgets = config["retrieval"]
    radii = profile_radii(tree, pools["A_str"], point, routing["gamma"], seed=config["seed"] + 11)
    representative = FaissHNSWRepresentativeIndex(active, m=8, ef_search=64) if active else None
    pmax = (budgets["fixed_response_budget"] - budgets["direct_reserve"]) // atlas_config.bucket_size
    # The configuration list is in cost order. Freeze feasibility before calibration.
    family = [RoutingConfig(**row) for row in routing["candidates"]]
    family = [c for c in family if c.h <= len(active) and c.p <= pmax]
    selected, risks = calibrate_routing(
        tree, pools["A_route"], point, radii, family,
        eta_route=routing["eta_route"], delta_route=routing["delta_route"],
        fixed_response_budget=budgets["fixed_response_budget"],
        direct_reserve=budgets["direct_reserve"], bucket_size=atlas_config.bucket_size,
        representative_search=representative.search if representative else None,
        cost_order=family, seed=config["seed"] + 13,
    )
    index_options = config['index']
    graph = build_corpus_hnsw(corpus, m=index_options['m'], ef_construction=index_options['ef_construction'], ef_search=index_options['full_depth'])
    ann = BudgetAwareHNSWCorpusIndex(graph, len(corpus), [leaf.bucket for leaf in active], full_depth=index_options['full_depth'], filtered_depth=index_options['filtered_depth'])
    if budgets['ann_path'] == 'general':
        ann = FullANNOnlyView(ann)
    elif budgets['ann_path'] != 'filtered':
        raise ValueError('unknown ANN completion path')
    service = FrozenBucketServer(tree, radii, selected, ann, fixed_response_budget=budgets['fixed_response_budget'], direct_reserve=budgets['direct_reserve'], representative_search=representative.search if representative else None)
    sources = assign_regions(tree, pools["A_route"])
    certificate = end_to_end_certificate(
        certified_flags=[leaf.certified for leaf in sources],
        delta_cov=risk["delta_cov"], delta_route=routing["delta_route"],
        eta_atlas=risk["eta_atlas"], eta_route=routing["eta_route"],
        eta_mass=risk["eta_mass"], routing_enabled=selected is not None,
    )
    return service, {
        "leaves": len(atlas_leaves(tree)),
        "certified_leaves": len(active),
        "routing_enabled": selected is not None,
        "routing_risk_upper": risks.get(selected),
        "calibrated_routes": [
            {"h": c.h, "p": c.p, "risk_upper": upper} for c, upper in risks.items()
        ],
        "deployment_coverage_lower": certificate.deployment_coverage_lower,
    }


def run(config):
    """Run all unfiltered test queries and report complete Top-10 containment."""
    faiss.omp_set_num_threads(1)
    corpus, pools, role_ids = prepare_synthetic(config)
    service, summary = offline(config, corpus, pools)
    endpoint = CandidateEndpoint(service, corpus)
    point = PrivacyOperatingPoint(**config['privacy'])
    rng = np.random.default_rng(config['seed'] + 14)
    responses, rows = [], []
    for index, query in enumerate(pools['test']):
        top10, ids = client_query(query, point, rng, endpoint)
        responses.append(ids)
        rows.append({'query': index, 'top10': top10, 'candidate_count': len(ids)})
    # This truth computation belongs to the evaluator, outside the client API.
    truth = plaintext_top10(pools['test'], corpus)
    summary.update({'data': 'synthetic demonstration; not manuscript results', 'dimension': corpus.shape[1], 'queries': len(rows), 'role_sizes': {key: len(value) for key, value in role_ids.items()}, 'strict_top10_containment_rate': strict_top10_rate(truth, responses), 'candidate_counts': sorted(set(map(len, responses))), 'example_local_geometry_margin': local_geometry_margin(pools['A_str'][0], corpus, bucket_size=config['atlas']['bucket_size']), 'results': rows})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(load_config(args.config)), indent=2))


if __name__ == '__main__':
    main()
