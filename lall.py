import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import polars as pl

    return (pl,)


@app.cell
def _():
    import duckdb

    DATABASE_URL = "etl_2050_pathways/2050_pathways.duckdb"
    engine = duckdb.connect(DATABASE_URL, read_only=True)
    return (engine,)


@app.cell
def _(engine):
    atlas_lall_cw = engine.sql('''
    WITH 
    atlas AS(
        SELECT 
            country_iso3_code,
            product_hs92_code, 
            year, 
            export_value, 
            export_rca 
        FROM 
            silver.hs92_country_product_year_4_latam
    ), 
    lall AS (
        SELECT * FROM cw.lall_hs92
    ), 
    lall_clasificacion AS (
        SELECT * EXCEPT(label) FROM silver.lall_clasificacion
    ),
    atlas_pesos AS (
        SELECT * FROM atlas LEFT JOIN lall ON atlas.product_hs92_code = lall.hs92
    ), 
    atlas_pesos_lall_code AS (
        SELECT 
            * 
        FROM 
            atlas_pesos 
        LEFT JOIN 
            lall_clasificacion 
        ON 
            atlas_pesos.sitc3 = lall_clasificacion.sitc_rev_3_code
    )
    SELECT * FROM atlas_pesos_lall_code
    '''
    ).pl()
    atlas_lall_cw
    return (atlas_lall_cw,)


@app.cell
def _(atlas_lall_cw, engine, pl):

    lall_diccionario = engine.sql(
        'SELECT * FROM "silver"."lall_diccionario"'
    ).pl()

    atlas_lall_cluster = atlas_lall_cw.with_columns(
        pl.col("export_value")*pl.col("weight")
    ).join(
        lall_diccionario, 
        on = "ldc_code"
    ).group_by(
        "country_iso3_code", "year", "label_broader"
    ).agg(
        pl.col("export_value").sum()
    ).drop_nans()
    atlas_lall_cluster
    return (atlas_lall_cluster,)


@app.cell
def _(atlas_lall_cluster, pl):
    from datetime import date

    atlas_lall_cluster_norm_year = atlas_lall_cluster.filter(pl.col("label_broader")!='LDC99').with_columns(
        (
         pl.col("export_value")/pl.col("export_value").sum().over("year", "country_iso3_code")   
        )*100
    ).with_columns(
        pl.col("year").map_elements(lambda x : date(x, 1, 1))
    )
    atlas_lall_cluster_norm_year
    return (atlas_lall_cluster_norm_year,)


@app.cell
def _(atlas_lall_cluster_norm_year):
    import altair as alt

    (
        alt.Chart(atlas_lall_cluster_norm_year).mark_area().encode(
        alt.X("year:T").axis(format="%Y", domain=False, tickSize=0).title("Año"),
        alt.Y("export_value:Q").title("Razón de Exportación [%]"),
        alt.Color("label_broader:N").scale(scheme="category20b").title("Tipo Producto"),
    ).properties(width=200, height=200).facet(facet="country_iso3_code:N", columns=4)
    ).properties(
        title={
            "text": "Bienes de exportación por contenido tecnológico, como razón del total, 1995-2024",
            "subtitle": "Clasificación de Lall",
        }   
    )


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
