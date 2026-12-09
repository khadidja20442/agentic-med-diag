// query: documents
MATCH (d:Document {source: $source})
RETURN d.external_id AS study_id, d.radgraph_run AS run,
       d.radgraph_tokenized_text AS tokenized_text
ORDER BY study_id;

// query: mentions
MATCH (d:Document {source: $source, radgraph_run: $run})
      -[:HAS_RADGRAPH_MENTION]->(m:RadiologyMention)
OPTIONAL MATCH (m)-[:IN_RADGRAPH_COMMUNITY]->
    (c:RadiologyCommunity {scope: $scope})
RETURN m.id AS id, m.text AS text, m.kind AS kind, m.assertion AS assertion,
       m.is_measurement AS measurement, m.start_ix AS start_ix, m.end_ix AS end_ix,
       m.study_id AS study_id, d.external_id AS document_study,
       m.radgraph_run AS run, m.raw_label AS raw_label, collect(c.id) AS communities
ORDER BY id;

// query: relations
MATCH (d:Document {source: $source, radgraph_run: $run})
      -[:HAS_RADGRAPH_MENTION]->(a:RadiologyMention)
      -[r:RADGRAPH_RELATION]->(b:RadiologyMention)
RETURN DISTINCT r.id AS id, a.id AS head, b.id AS tail,
       r.type AS type, r.radgraph_run AS run
ORDER BY id;

// query: communities
MATCH (c:RadiologyCommunity {scope: $scope})
RETURN c.id AS id, c.analysis_id AS analysis_id, c.radgraph_run AS run,
       c.concept_count AS concept_count, c.mention_count AS mention_count,
       c.cluster_id AS cluster_id
ORDER BY id;

// query: canonical
UNWIND $records AS row
MATCH (m:RadiologyMention {id: row.id, radgraph_run: $run})
SET m.canonical_id = row.canonical_id,
    m.canonical_name = row.canonical_name,
    m.canonicalization_version = 'iu_casefold_assertion_v1'
RETURN count(m) AS written;

// query: verify_canonical
MATCH (d:Document {source: $source, radgraph_run: $run})
      -[:HAS_RADGRAPH_MENTION]->(m:RadiologyMention)
RETURN count(DISTINCT m) AS mentions,
       count(DISTINCT m.canonical_id) AS canonical_terms,
       count(m.canonical_id) AS normalized_mentions;

// query: schema
CREATE CONSTRAINT iu_radgraph_report_id IF NOT EXISTS
FOR (r:RadiologyCommunityReport) REQUIRE r.id IS UNIQUE;

// query: unlink_reports
MATCH (c:RadiologyCommunity {scope: $scope, analysis_id: $analysis_id})
      -[link:HAS_RADGRAPH_REPORT]->(:RadiologyCommunityReport)
DELETE link;

// query: reports
UNWIND $records AS row
MATCH (c:RadiologyCommunity {id: row.community_id, analysis_id: $analysis_id})
MERGE (r:RadiologyCommunityReport {id: row.report_id})
ON CREATE SET r += row.props, r.review_status = 'unreviewed'
WITH c, r, row
WHERE r.report_sha256 = row.props.report_sha256
MERGE (c)-[:HAS_RADGRAPH_REPORT]->(r)
RETURN count(r) AS written;

// query: verify_reports
MATCH (c:RadiologyCommunity {scope: $scope, analysis_id: $analysis_id})
OPTIONAL MATCH (c)-[:HAS_RADGRAPH_REPORT]->(r:RadiologyCommunityReport)
RETURN count(DISTINCT c) AS communities, count(r) AS links,
       count(DISTINCT r) AS reports;

// query: review_parents
UNWIND $records AS row
MATCH (c:RadiologyCommunity {id: row.community_id, analysis_id: $analysis_id})
OPTIONAL MATCH (c)-[:HAS_RADGRAPH_REPORT]->(r:RadiologyCommunityReport)
WITH c, row, collect(r) AS active
WHERE size(active) = 1 AND (
  (active[0].id = row.props.correction_of AND
   active[0].report_sha256 = row.props.original_report_sha256)
  OR (active[0].id = row.report_id AND
      active[0].report_sha256 = row.props.report_sha256))
RETURN count(c) AS matched
