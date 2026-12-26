 -- depends_on: {{ ref('latam_iso3_code') }}
SELECT
  *
FROM
  read_csv({{ source("s3_atlas", "hs92_country_product_year_4") }})
WHERE
  country_iso3_code IN (
    SELECT
      country_iso3_code
    FROM
      {{ ref('latam_iso3_code') }}
  );