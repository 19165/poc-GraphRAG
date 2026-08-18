from typing import Dict, Any

# =====================================================================
# Production Parameterized Cypher Template Library
# =====================================================================

CYPHER_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "ENTITY_SUBGRAPH_2HOP": {
        "description": "Retrieves 1-hop and 2-hop domain neighborhood surrounding target entities",
        "query": """
            MATCH (s:Entity)
            WHERE toLower(s.name) IN $entity_names OR any(alias IN s.aliases WHERE toLower(alias) IN $entity_names)
            MATCH path = (s)-[r]-(t:Entity)
            WHERE NOT type(r) IN ['HAS_CHAPTER', 'HAS_SECTION', 'CONTAINS_CHUNK', 'NEXT_CHUNK', 'MENTIONS']
            RETURN 
                s.name AS source_entity,
                labels(s)[1] AS source_type,
                type(r) AS relation_type,
                t.name AS target_entity,
                labels(t)[1] AS target_type,
                r.source_chunk_id AS source_chunk_id,
                r.description AS description,
                r.confidence AS confidence
            LIMIT $limit;
        """,
    },
    "ENTITY_USAGE_DEPENDENCY": {
        "description": "Explores what components/methods a target entity USES or is USED BY",
        "query": """
            MATCH (s:Entity)
            WHERE toLower(s.name) IN $entity_names OR any(alias IN s.aliases WHERE toLower(alias) IN $entity_names)
            OPTIONAL MATCH (s)-[r_out:USES]->(t_out:Entity)
            OPTIONAL MATCH (s_in:Entity)-[r_in:USES]->(s)
            WITH s, r_out, t_out, s_in, r_in
            UNWIND [
                {source: s.name, s_type: labels(s)[1], relation: 'USES', target: t_out.name, t_type: labels(t_out)[1], chunk: r_out.source_chunk_id, desc: r_out.description},
                {source: s_in.name, s_type: labels(s_in)[1], relation: 'USES', target: s.name, t_type: labels(s)[1], chunk: r_in.source_chunk_id, desc: r_in.description}
            ] AS row
            WITH row
            WHERE row.source IS NOT NULL AND row.target IS NOT NULL
            RETURN DISTINCT
                row.source AS source_entity,
                row.s_type AS source_type,
                row.relation AS relation_type,
                row.target AS target_entity,
                row.t_type AS target_type,
                row.chunk AS source_chunk_id,
                row.desc AS description
            LIMIT $limit;
        """,
    },
    "ENTITY_COMPARISON": {
        "description": "Compares two or more entities via shared neighbors, tasks, or COMPARES_WITH edges",
        "query": """
            MATCH (e1:Entity), (e2:Entity)
            WHERE (toLower(e1.name) = $entity_1 OR any(a IN e1.aliases WHERE toLower(a) = $entity_1))
              AND (toLower(e2.name) = $entity_2 OR any(a IN e2.aliases WHERE toLower(a) = $entity_2))
              AND id(e1) <> id(e2)
            OPTIONAL MATCH (e1)-[r_comp:COMPARES_WITH]-(e2)
            OPTIONAL MATCH (e1)-[r1]->(shared:Entity)<-[r2]-(e2)
            RETURN 
                e1.name AS entity_1,
                e2.name AS entity_2,
                type(r_comp) AS direct_comparison_relation,
                r_comp.source_chunk_id AS direct_chunk_id,
                shared.name AS shared_neighbor,
                type(r1) AS e1_relation_to_shared,
                type(r2) AS e2_relation_to_shared,
                r1.source_chunk_id AS e1_chunk_id,
                r2.source_chunk_id AS e2_chunk_id
            LIMIT $limit;
        """,
    },
    "DOCO_HIERARCHICAL_CONTEXT": {
        "description": "Retrieves chapter/section hierarchy outline and sequential chunks",
        "query": """
            MATCH (c:Chapter)-[:HAS_SECTION]->(s:Section)-[:CONTAINS_CHUNK]->(k:Chunk)
            WHERE ($chapter_title IS NULL OR toLower(c.title) CONTAINS toLower($chapter_title))
              AND ($section_title IS NULL OR toLower(s.title) CONTAINS toLower($section_title))
            OPTIONAL MATCH (k)-[:NEXT_CHUNK]->(next_k:Chunk)
            RETURN 
                c.title AS chapter_title,
                s.title AS section_title,
                k.id AS chunk_id,
                k.page_number AS page_number,
                k.content AS chunk_content,
                next_k.id AS next_chunk_id,
                next_k.content AS next_chunk_content
            ORDER BY c.chapter_number, s.section_number, k.id
            LIMIT $limit;
        """,
    },
    "CHUNK_GROUNDED_ENTITIES": {
        "description": "Retrieves all domain entities mentioned by a set of Chunk IDs",
        "query": """
            MATCH (k:Chunk)-[:MENTIONS]->(e:Entity)
            WHERE k.id IN $chunk_ids
            RETURN 
                k.id AS chunk_id,
                k.page_number AS page_number,
                e.name AS entity_name,
                labels(e)[1] AS entity_type,
                e.aliases AS aliases
            LIMIT $limit;
        """,
    },
}
