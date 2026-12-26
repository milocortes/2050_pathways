default:
    @just --list

[working-directory: 'etl_2050_pathways']
build:
  uv run dbt build

[working-directory: 'etl_2050_pathways']
doc-generate:
  uv run dbt docs generate