import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import pandas as pd
    import polars as pl
    import networkx as nx
    import matplotlib.pyplot as plt
    import numpy as np
    import altair as alt

    return alt, np, nx, pl, plt


@app.cell
def _():
    import duckdb

    DATABASE_URL = "etl_2050_pathways/2050_pathways.duckdb"
    engine = duckdb.connect(DATABASE_URL, read_only=False)
    return (engine,)


@app.cell
def _(pl):
    top_edges = pl.read_database_uri(
        'SELECT * FROM "silver"."top_edges_hs92"',
        "duckdb:///etl_2050_pathways/2050_pathways.duckdb",
        engine="adbc")


    umap_layout = pl.read_database_uri(
        'SELECT * FROM "silver"."umap_layout_hs92"',
        "duckdb:///etl_2050_pathways/2050_pathways.duckdb",
        engine="adbc")
    return top_edges, umap_layout


@app.cell
def _(nx, top_edges, umap_layout):
    ## Instancia gráfica
    G=nx.Graph()

    ## Define nodos
    for record in umap_layout.to_numpy():
        G.add_node(record[0], pos=(record[1], record[2]), cluster=record[3], value=record[3])

    ## Define edges
    for i,j in top_edges.to_numpy():
        G.add_edge(i, j)
    return (G,)


@app.cell
def _(G, nx, plt):
    ## Visualizamos espacio producto
    pos=nx.get_node_attributes(G,'pos')
    plt.figure(figsize=(25, 15))

    # Adjust font size
    font_sizes_gl = 10  # or any other size

    # Define your color mapping
    color_map_gl = {
      "Minerals" : "#8C6239",
      "Electronic and Electrical Goods" : "#38B2AC",
      "Metalworking and Electrical Machinery and Parts" : "#2B6CB0",
      "Textile Apparel and Accessories" : "#2D8A57",
      "Industrial Chemicals and Metals" : "#805AD5",
      "Agriculture" : "yellow",
      "Textile and Home Goods" : "gray",
      "Construction, Building, and Home Supplies" : "#DD6B20"
    }
    node_colors_gl = [color_map_gl[G.nodes[node]['value']] for node in G.nodes()]

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_color=node_colors_gl, alpha=0.7)

    # Draw edges with transparency
    nx.draw_networkx_edges(G, pos, alpha=0.1)


    # Remove the axes
    plt.axis('off')

    # Show the plot
    plt.show()


@app.cell
def _(G):
    from networkit import overview, nxadapter, embedding, engineering
    import networkit as nk

    g_nk = nxadapter.nx2nk(G, data=True)
    overview(g_nk)
    return embedding, engineering, g_nk


@app.cell
def _(umap_layout):
    umap_layout


@app.cell
def _(embedding, engineering, g_nk, np):
    engineering.setSeed(42, useThreadId=False)
    g_embedding = embedding.Node2Vec(
        G = g_nk, 
        N = 10,
        L = 200,
        D = 128
    )
    g_embedding.run()
    g_np_embedding = np.array(g_embedding.getFeatures())
    return (g_np_embedding,)


@app.cell
def _(pl, umap_layout):
    rca = pl.read_database_uri(
        'SELECT * FROM "silver"."hs92_country_product_year_4_latam"',
        "duckdb:///etl_2050_pathways/2050_pathways.duckdb",
        engine="adbc").filter(
            (pl.col("year")==2024) & 
            (pl.col("product_hs92_code").is_in(umap_layout["product_hs92_code"]))

        ).with_columns(
            pl.col("product_hs92_code").cast(pl.String)
        )
    rca
    return (rca,)


@app.cell
def _(rca):
    rca_pivot = rca.pivot(
        "product_hs92_code", 
        index="country_iso3_code", 
        values="export_rca"
    ).fill_null(0.0).sort("country_iso3_code")
    rca_pivot
    return (rca_pivot,)


@app.cell
def _(np, rca_pivot, umap_layout):
    rca_pivot.filter(
            country_iso3_code="MEX"
        ).drop(
            "country_iso3_code"
        ).select(umap_layout["product_hs92_code"].to_list()).to_numpy().flatten()[:, np.newaxis]


@app.cell
def _(g_np_embedding, np, rca_pivot, umap_layout):
    rca_pivot.filter(country_iso3_code='MEX').select(umap_layout["product_hs92_code"].to_list()).to_numpy().flatten()[:, np.newaxis]*g_np_embedding


@app.cell
def _(g_np_embedding, np, pl, rca_pivot, umap_layout):
    import polars.selectors as cs

    def build_design_mat(pais : str)-> pl.DataFrame:
        rca_pais = rca_pivot.filter(
            country_iso3_code=pais
        ).drop(
            "country_iso3_code"
        ).select(umap_layout["product_hs92_code"].to_list()).to_numpy().flatten()[:, np.newaxis]

        df_design = umap_layout.select("product_hs92_code")

        df_design = pl.concat([df_design, pl.DataFrame(rca_pais * g_np_embedding)], how="horizontal_extend")

        df_design = df_design.unpivot(cs.numeric(), index="product_hs92_code")

        df_design = df_design.with_columns(
            country_iso3_code = pl.lit(pais)
        )

        return df_design


    design_mat = pl.concat([build_design_mat(pais) for pais in rca_pivot["country_iso3_code"].to_list() ])
    design_mat
    return cs, design_mat


@app.cell
def _(engine):
    lall_hs92_ldc_code = engine.sql('''
        WITH lall_hs92 AS(
            SELECT * FROM "cw"."lall_hs92"
        ), lall_clasificacion AS(
            SELECT * FROM "silver"."lall_clasificacion"
        ), lall_diccionario AS(
            SELECT * FROM "silver"."lall_diccionario"
        ), lall_hs92_ldc_code AS(
            SELECT hs92, weight, ldc_code FROM lall_hs92 LEFT JOIN lall_clasificacion ON lall_hs92.sitc3 = lall_clasificacion.sitc_rev_3_code
        )

        SELECT *  FROM lall_hs92_ldc_code 
    ''').pl()

    lall_hs92_ldc_code
    return (lall_hs92_ldc_code,)


@app.cell
def _(engine):
    lall_diccionario = engine.sql('SELECT * FROM "silver"."lall_diccionario"').pl()
    lall_diccionario
    return (lall_diccionario,)


@app.cell
def _(lall_diccionario, lall_hs92_ldc_code):
    lall_hs92_ldc_broader = lall_hs92_ldc_code.join(
        lall_diccionario, 
        on = "ldc_code"
    ).drop("ldc_code", "label")
    lall_hs92_ldc_broader
    return (lall_hs92_ldc_broader,)


@app.cell
def _(design_mat, lall_hs92_ldc_broader, pl):
    intensidad_design_mat = design_mat.join(
        lall_hs92_ldc_broader, 
        left_on="product_hs92_code", 
        right_on="hs92"
    ).with_columns(
        intensidad = pl.col("value")*pl.col("weight")
    ).group_by("country_iso3_code", "label_broader","variable").agg(pl.col("intensidad").sum())

    intensidad_design_mat = intensidad_design_mat.pivot("variable", index=["country_iso3_code", "label_broader"] , values="intensidad")
    intensidad_design_mat
    return (intensidad_design_mat,)


@app.cell
def _(np, p1, p2):
    d = np.linalg.norm(p1 - p2)


@app.cell
def _(intensidad_design_mat, np):
    np.apply_along_axis(
        np.linalg.norm, 
        1, 
        intensidad_design_mat.drop("country_iso3_code", "label_broader").to_numpy()
    )


@app.cell
def _(cs, intensidad_design_mat, np):
    intensidad_design_mat_norma = intensidad_design_mat.select("country_iso3_code", "label_broader").with_columns(
        norma = np.apply_along_axis(
        np.linalg.norm, 
        1, 
        intensidad_design_mat.drop("country_iso3_code", "label_broader").to_numpy()
    )
    ).pivot("label_broader", index="country_iso3_code" , values="norma").with_columns(
        (cs.numeric() - cs.numeric().min()) / (cs.numeric().max() - cs.numeric().min())
    )
    intensidad_design_mat_norma
    return (intensidad_design_mat_norma,)


@app.cell
def _(alt, cs, intensidad_design_mat_norma):

    alt.Chart(intensidad_design_mat_norma.unpivot(cs.numeric(), index="country_iso3_code")).mark_rect().encode(
        x='variable:O',
        y='country_iso3_code:O',
        color='value:Q'
    ).properties(width=500, height=500)

    return


@app.cell
def _(cs, intensidad_design_mat_norma):
    intensidad_design_mat_norma.unpivot(cs.numeric(), index="country_iso3_code")


if __name__ == "__main__":
    app.run()
