# Agent du depot sur les memes examens : comptes rendus contre descriptions

Copier le dossier `agent_iu/` a la racine de `agentic-med-diag`.

A ajouter avant de commencer :
- `data/reports/{study_id}.txt` : les comptes rendus (Drive `iu/reports/`)
- `data/e2_questions.json` : sortie du notebook E2
- `cp agent_iu/env.example agent_iu/.env` puis remplir (ne jamais commiter)

Commandes, depuis la racine du depot, une par une :

    uv sync
    uv run python agent_iu/run.py build
    docker compose --env-file agent_iu/.env -f agent_iu/docker-compose.yml up -d
    uv run --env-file agent_iu/.env am-diag graphs create --graph-id e2_text --neo4j-uri bolt://localhost:7701 --vector-url-env E2_TEXT_QDRANT
    uv run --env-file agent_iu/.env am-diag graphs create --graph-id e2_vlm --neo4j-uri bolt://localhost:7702 --vector-url-env E2_VLM_QDRANT
    uv run --env-file agent_iu/.env am-diag projects create --project e2_text --graphs e2_text
    uv run --env-file agent_iu/.env am-diag projects create --project e2_vlm --graphs e2_vlm
    uv run --env-file agent_iu/.env python agent_iu/run.py load
    uv run --env-file agent_iu/.env python agent_iu/run.py ask --limit 3

Si les 3 reponses sont correctes : `... run.py ask --limit 0`.
Resultats : `agent_iu/answers_text.jsonl` et `answers_vlm.jsonl`.

Limites :
- `build` sans GPU est lent et demande plusieurs Go de memoire.
- Ces graphes sont construits par le pipeline du depot (GLiNER/GLiREL) sur les
  examens E2 ; ce ne sont pas le graphe RadGraph ni le graphe VLM existants.
- Les negations ne sont pas verifiees dans les graphes.
- Les questions de comptage et d'enumeration sont difficiles pour un agent qui
  ne retrouve qu'une partie des passages.
