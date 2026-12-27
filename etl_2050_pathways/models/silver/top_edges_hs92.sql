WITH top_edges_hs92 AS (

SELECT * FROM {{ ref('raw_top_edges_hs92') }}

)

SELECT
    format('{:04d}', product_hs92_code_source) as product_hs92_code_source, 
    format('{:04d}', product_hs92_code_target) as product_hs92_code_target 
FROM top_edges_hs92
