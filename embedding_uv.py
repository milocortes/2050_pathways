import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Graph Embedding
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Las *incrustaciones de gráficas* (*Graph embeddings*) transforman la información estructural de gráficas a un espacio de menor dimensión (*espacio latente* o *espacio de  embedding*). Los *embeddings* capturan esta información estructural de forma compacta, facilitando tareas de visualización, agrupación, clasificación, predicción, etc.

    <center>
        <img src="https://github.com/milocortes/2050_pathways/blob/main/images/embedding.png?raw=true" alt="\" width="600" height="600">
    </center>

    Existen distintas estrategias para construir estos embeddings que van desde algoritmos clásicos de gráficas que usan la topología de la red, a técnicas de algebra lineal que descomponen las matrices que representan a las redes, o métodos más avanzados que utilizan métodos de aprendizaje profundo (Graph Neural Networks, por ejemplo).

    Kamiński et al (2026) agrupa en dos grupos las técnicas de embedding de acuerdo a su enfoque de aplicación:
    - **Classical node embeddings** : Intentan construir el embedding en un espacio geométrico asignando coordenadas a cada nodo, de modo que los nodos cercanos tengan una mayor probabilidad de compartir una arista —o de ser similares— que aquellos que se encuentran lejos unos de otros. Estos métodos suelen usarse en tareas de predicción de aristas, donde se busca que el embedding tenga la propiedad de que la mayor parte de las aristas de la red puedan predecirse a partir de las coordenadas de los nodos.
    - **Structural node embeddings** : incluyen información sobre la posición global de un nodo en la red o sobre la estructura de la vecindad local del nodo en la red. Estos métodos se utilizan con mayor frecuencia en tareas de clasificación de nodos.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Algoritmos basados en Caminatas Aleatorias

    Los metodos de embedding de nodos basados en caminatas aleatorias están inpirados en el algoritmo **Word2Vec** (Mikolov, 2013) para embeddings de palabras y usado frecuentemente en *Procesamiento de Lenguaje Natural*. Word2Vec se basa en el supuesto que *las palabras son conocidas por la compañía que tienen*. Para una palabra determinada se genera una representación vectorial (embedding) mediante la creación de ventanas de contexto a partir de oraciones que contienen dicha palabra. Una ventana de contexto para una palabra dada suele consistir de $\ell$ palabras en una oración. Se asume que se tiene un conjunto de palabras $W$ donde cada palabra es identificada con un ID único $[w]$, donde $w=|W|$.

    $\Theta(\ln n)$

    \begin{equation}
    q_{i, j}=\frac{\exp \left(e_{t, j}^T e_{s, i}\right)}{\sum_{\ell=1}^{|W|} \exp \left(e_{t, \ell}^T e_{s, i}\right)} .
    \end{equation}
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The key difference between shallow node embeddings (e.g., Node2Vec ) and deep node embeddings (e.g., GNNs ) is the choice of the encoder $\mathrm{ENC}(v, \mathcal{G})=\mathbf{z}_v \in \mathbb{R}^d$. Specifically, shallow node embedding techniques rely on embedding nodes into low-dimensional vectorial representations $\mathbf{z}_v$ via a shallow embedding lookup table such that the likelihood of preserving neighborhoods is maximized, i.e. nearby nodes should receive similar embeddings while distant nodes should receive distinct embedding. These techniques generalize the famous SkipGram model for obtaining low-dimensional word embeddings, in which sequences of words are now interpreted as sequences of nodes, e.g., given via randomly-generated walks:

    Specifically, given a random walk $\mathcal{W}=\left(v_{\pi(1)}, \ldots, v_{\left.\pi_{( } k\right)}\right)$ of length $k$ starting at node $v \in \mathcal{V}$, the objective is to maximize the likelihood of observing node $v_{\pi(i)}$ given node $v$. This objective can be efficiently trained via stochastic gradient descent in a contrastive learning scenario

    \begin{equation}
    \mathcal{L}=\sum_{w \in \mathcal{W}}-\log \left(\sigma\left(\mathbf{z}_v^{\top} \mathbf{z}_w\right)\right)+\sum_{w \sim \mathcal{V} \backslash \mathcal{W}}-\log \left(1-\sigma\left(\mathbf{z}_v^{\top} \mathbf{z}_w\right)\right),
    \end{equation}

    in which non-existent walks (so called negative examples) are sampled and trained jointly, and $\sigma$ denotes the sigmoid function. Noteworthy, the dot-product $\mathbf{z}_v^{\top} \mathbf{z}_w$ between the embeddings is usually used to measure similarity, but other similarity measures are applicable as well.

    Importantly, shallow node embeddings are trained in an unsupervised fashion, and can eventually be used as input for a given down-stream task, e.g., in node-level tasks $\mathbf{Z}_v$ can directly be used as input to a final classifier. For edge-level tasks, edge-level representations can be obtained via averaging $\frac{1}{2}\left(\mathbf{z}_v+\mathbf{z}_w\right)$ or via the Hadamard product $\mathbf{z}_v \odot \mathbf{Z}_w$.

    Despite the simplicity of node embedding techniques, they are also subject to certain shortcomings. In particular, they fail to incorporate rich feature information attached to nodes and edges, and cannot be trivially applied to unseen graphs as learnable parameters are fixed to the nodes of a particular graph (making this approach transductive by nature and hard-to-scale due to the $\mathcal{O}(|\mathcal{V}| \cdot d)$ parameter complexity). However, it is still a commonly used technique to preserve structural graph information into fixed-size vectors, and is often times also used to generate inputs to GNNs for further processing in case the initial set of node features is not rich.
    """)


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
def _(pl, rca):
    rca_pivot = rca.with_columns(
        (pl.col("pci") - pl.col("pci").min()) / (pl.col("pci").max() - pl.col("pci").min())
    ).with_columns(
        export_rca = pl.col("export_rca")*pl.col("global_market_share")*pl.col("pci")
    ).pivot(
        "product_hs92_code", 
        index="country_iso3_code", 
        values="export_rca"
    ).fill_null(0.0).sort("country_iso3_code")
    rca_pivot
    return (rca_pivot,)


@app.cell
def _():
    return


@app.cell
def _(pl, rca):
    def group_describe(col: str, percentiles=(0.25, 0.5, 0.75)):
      expr = pl.col(col)
      return {
          "count": expr.count(),
          "null_count": expr.null_count(),
          "mean": expr.mean(),
          "std": expr.std(),
          "min": expr.min(),
          "max": expr.max(),
      }

    rca.select("country_iso3_code", "product_hs92_code", "export_rca").group_by("country_iso3_code", maintain_order=True).agg(
        **group_describe("export_rca")
    )

    return


@app.cell
def _(pl, rca):
    rca.select(
        "country_iso3_code", "product_hs92_code", "export_rca", "pci"
    ).with_columns(
        (pl.col("pci") - pl.col("pci").min()) / (pl.col("pci").max() - pl.col("pci").min())
    ).with_columns(
        rca_ajustado = pl.col("export_rca")*pl.col("pci")
    )


@app.cell
def _(pl, rca):
    rca.select(
        "country_iso3_code", "product_hs92_code", "export_rca", "pci"
    ).with_columns(
        export_rca = pl.when(
            pl.col("export_rca")>=1.0
        ).then(1.0).otherwise(0.0)
    )


@app.cell
def _(rca_pivot):
    rca_pivot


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Clasificación de Lall (2000)
    """)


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Clusters Espacio-Producto
    """)


@app.cell
def _(cs, design_mat, np, pl, umap_layout):
    intensidad_cluster_sp = design_mat.join(
        umap_layout.select("product_hs92_code", "product_space_cluster_name"), 
        on = "product_hs92_code"
    ).group_by(
        "country_iso3_code", "product_space_cluster_name", "variable"
    ).agg(
        pl.col("value").sum()
    ).pivot("variable", 
            index=["country_iso3_code", "product_space_cluster_name"]
    , values="value")


    intensidad_cluster_sp_norma = intensidad_cluster_sp.select("country_iso3_code", "product_space_cluster_name").with_columns(
        norma = np.apply_along_axis(
        np.linalg.norm, 
        1, 
        intensidad_cluster_sp.drop("country_iso3_code", "product_space_cluster_name").to_numpy()
    )
    ).pivot("product_space_cluster_name", index="country_iso3_code" , values="norma").with_columns(
        (cs.numeric() - cs.numeric().min()) / (cs.numeric().max() - cs.numeric().min())
    )
    intensidad_cluster_sp_norma
    return (intensidad_cluster_sp_norma,)


@app.cell
def _(alt, cs, intensidad_cluster_sp_norma):
    alt.Chart(intensidad_cluster_sp_norma.unpivot(cs.numeric(), index="country_iso3_code")).mark_rect().encode(
        x='variable:O',
        y='country_iso3_code:O',
        color='value:Q'
    ).properties(width=500, height=500)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## HS92 Product Level 1
    """)


@app.cell
def _():
    hs92_grupos = {
      "0": "Textiles, garments, footwear and furniture",
      "1": "Vegetables, animals, wood and paper",
      "2": "Stone, glass and ceramics",
      "3": "Minerals, fuels, ores and salts",
      "4": "Metals",
      "5": "Chemicals and plastics",
      "6": "Transport vehicles",
      "7": "Machinery and instruments",
      "8": "Electronics",
      "9": "Other"
    }
    return (hs92_grupos,)


@app.cell
def _(cs, design_mat, hs92_grupos, np, pl):
    intensidad_cluster_hs92 = design_mat.with_columns(
        pl.col("product_hs92_code").map_elements(
            lambda x : hs92_grupos[x[0]], 
            return_dtype=pl.self_dtype()
        ).alias("cluster_name")
    ).group_by(
        "country_iso3_code", "cluster_name", "variable"
    ).agg(
        pl.col("value").sum()
    ).pivot("variable", 
            index=["country_iso3_code", "cluster_name"]
    , values="value")

    intensidad_cluster_hs92_norma = intensidad_cluster_hs92.select("country_iso3_code", "cluster_name").with_columns(
        norma = np.apply_along_axis(
        np.linalg.norm, 
        1, 
        intensidad_cluster_hs92.drop("country_iso3_code", "cluster_name").to_numpy()
    )
    ).pivot("cluster_name", index="country_iso3_code" , values="norma").with_columns(
        (cs.numeric() - cs.numeric().min()) / (cs.numeric().max() - cs.numeric().min())
    )
    intensidad_cluster_hs92_norma
    return (intensidad_cluster_hs92_norma,)


@app.cell
def _(alt, cs, intensidad_cluster_hs92_norma):
    alt.Chart(intensidad_cluster_hs92_norma.unpivot(cs.numeric(), index="country_iso3_code")).mark_rect().encode(
        x='variable:O',
        y='country_iso3_code:O',
        color='value:Q'
    ).properties(width=500, height=500)


if __name__ == "__main__":
    app.run()
