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

    return np, nx, pl, plt


@app.cell
def _():
    import duckdb

    DATABASE_URL = "etl_2050_pathways/2050_pathways.duckdb"
    engine = duckdb.connect(DATABASE_URL, read_only=False)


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
    return color_map_gl, node_colors_gl


@app.cell
def _(G):
    from node2vec import Node2Vec
    from sklearn.manifold import TSNE

    # Assuming 'gml_graph' is your loaded graph from the GML file
    node2vec_gl = Node2Vec(G, dimensions=64, walk_length=100, num_walks=200, workers=4)
    model_gl = node2vec_gl.fit(window=10, min_count=1, batch_words=4)

    # Extract node embeddings into a dictionary
    embeddings_gl = {str(node): model_gl.wv[str(node)] for node in G.nodes()}
    return TSNE, embeddings_gl


@app.cell
def _(G, TSNE, embeddings_gl, node_colors_gl, np, plt):
    # Transform the embeddings into a list of vectors for t-SNE
    node_embeddings_gl_n = [embeddings_gl[str(node)] for node in G.nodes()]
    node_embeddings_array_gl = np.array(node_embeddings_gl_n)  # Convert list to NumPy array

    # Initialize and fit t-SNE
    tsne_model_gl = TSNE(n_components=2, learning_rate='auto', init='random')
    tsne_features_gl = tsne_model_gl.fit_transform(node_embeddings_array_gl)

    # Plot the nodes with t-SNE embeddings and color by their 'value'
    plt.figure(figsize=(12, 8))
    plt.scatter(tsne_features_gl[:, 0], tsne_features_gl[:, 1], color=node_colors_gl, alpha=0.7)

    # Optionally, add labels for each point
    #for i, node in enumerate(gml_graph.nodes()):
    #    plt.annotate(node, (tsne_features[i, 0], tsne_features[i, 1]))

    plt.xlabel('t-SNE Feature 0')
    plt.ylabel('t-SNE Feature 1')
    plt.title('t-SNE Visualization of Node Embeddings')
    plt.show()
    return (node_embeddings_array_gl,)


@app.cell
def _(embeddings_gl, np, pl):
    productos_hs92_4d = np.array(list(embeddings_gl.keys())).astype(int)
    productos_hs92_4d = [f"{i:04d}"for i in productos_hs92_4d]
    productos_hs92_4d.sort()          

    rca = pl.read_database_uri(
        'SELECT * FROM "silver"."hs92_country_product_year_4_latam"',
        "duckdb:///etl_2050_pathways/2050_pathways.duckdb",
        engine="adbc").filter(
            (pl.col("year")==2024) & 
            (pl.col("product_hs92_code").is_in(productos_hs92_4d))

        ).with_columns(
            pl.col("product_hs92_code").cast(pl.String)
        )
    rca
    return productos_hs92_4d, rca


@app.cell
def _(productos_hs92_4d, rca):
    rca_pivot = rca.pivot(
        "product_hs92_code", 
        index="country_iso3_code", 
        values="export_rca"
    ).fill_null(0.0).select(
        ["country_iso3_code"] + [str(i) for i in productos_hs92_4d]
    ).sort("country_iso3_code")
    rca_pivot
    return (rca_pivot,)


@app.cell
def _(color_map_gl, node_embeddings_array_gl, np, pl, rca_pivot, umap_layout):
    def build_design_mat(pais : str)-> pl.DataFrame:
        rca_pais = rca_pivot.filter(
            country_iso3_code=pais
        ).drop(
            "country_iso3_code"
        ).to_numpy().flatten()[:, np.newaxis]

        df_design = umap_layout.select("product_hs92_code", "product_space_cluster_name").sort("product_hs92_code")

        df_design = pl.concat([df_design, pl.DataFrame(rca_pais * node_embeddings_array_gl)], how="horizontal_extend")
        df_design = (
            df_design.
                drop("product_hs92_code").
                group_by("product_space_cluster_name").
                sum().
                unpivot(index="product_space_cluster_name", variable_name="dim").
                pivot("product_space_cluster_name", index="dim").drop("dim")
        )
        df_design = df_design.with_columns(
            pais = pl.lit(pais)
        ).select(["pais"] + list(color_map_gl.keys()))
        return df_design



    return (build_design_mat,)


@app.cell
def _(build_design_mat, pl, rca_pivot):
    design_mat = pl.concat([build_design_mat(pais) for pais in rca_pivot["country_iso3_code"].to_list() ])
    design_mat
    return (design_mat,)


@app.cell
def _(design_mat):
    design_mat.group_by("pais").sum()


if __name__ == "__main__":
    app.run()
