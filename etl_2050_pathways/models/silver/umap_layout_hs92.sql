WITH umap_layout_hs92 AS (

SELECT * FROM {{ ref('raw_umap_layout_hs92') }}

)

SELECT
    format('{:04d}', product_hs92_code) as product_hs92_code, 
    product_space_x,
    product_space_y,
    product_space_cluster_name
FROM umap_layout_hs92


