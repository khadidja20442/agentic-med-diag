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
