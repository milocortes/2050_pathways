WITH lall_clasificacion AS (

SELECT * FROM {{ ref('raw_lall_clasificacion') }}

)

SELECT
    format('{:03d}', sitc_rev_3_code) as sitc_rev_3_code, 
	label,
	ldc_code
FROM lall_clasificacion