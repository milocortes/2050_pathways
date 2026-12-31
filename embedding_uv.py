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

    Los metodos de embedding de nodos basados en caminatas aleatorias están inpirados en el algoritmo **Word2Vec** (Mikolov, 2013) para embeddings de palabras y usado frecuentemente en *Procesamiento de Lenguaje Natural*. Word2Vec se basa en el supuesto que *las palabras son conocidas por la compañía que tienen*. Para una palabra determinada se genera una representación vectorial (embedding) mediante la creación de ventanas de contexto a partir de oraciones que contienen dicha palabra. Una ventana de contexto para una palabra dada suele consistir de $\ell$ palabras precedentes y posteriores a la palabra en una oración. Se asume que se tiene un conjunto de palabras $W$ donde cada palabra es identificada con un ID único $[w]$, donde $w=|W|$.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La implementación de Word2Vec que consideramos usa un modelo conocido como **Skip-Gram** para aprender el embedding. Por ejemplo, considerando una ventana de contexto de tamaño 5 (esto es, tomamos $\ell = 2$) y la secuencia : "Graph *embedding maps* **nodes** *to vector* space". El modelo es entrenado para predecir las palabras en *cursivas* dada la palabra "**nodes**" como insumo. SkipGram asocia dos vectores de embeddings con cada palabra. Sea $\mathbf{E}_s$ y $\mathbf{E}_t$ las matrices de los embeddings "*fuente*" y "*target*". Estas matrices intentan capturar las relaciones entre las palabras de insumo y las palabras que pretenden predecir.

    Para ambas matrices la *i*-esima columna (denotada respectivamente como $e_{s,i}$ y $e_{t,i}$) está asociada con la palabra $i \in [w]$. Como resultado esas matrices tienen dimensión $k \times w$ donde $k$ es la dimensión deseada del embedding.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Dada una palabra $i \in [w]$, la probabilidad $p_{i,j}$ de observar la palabra $j \in [w]$ en su vecindad es calculada por la función softmax $q_{i,j}$

    \begin{equation}
    q_{i, j}=\frac{\exp \left(e_{t, j}^T e_{s, i}\right)}{\sum_{\ell=1}^{|W|} \exp \left(e_{t, \ell}^T e_{s, i}\right)} .
    \end{equation}


    El modelo es entrenado mediante una estimación por maxima verosimilitud.

    Para adaptar estos métodos basados en palabras a redes, es necesario encontrar nociones similares de *palabras*, *oraciones* y *palabras cercanas* que sean aplicables a las redes, así como ajustar la función objetivo que debe optimizarse. El reto principal es que para redes empíricas el número de nodos es mucho más grande que el corpus de palabras del entorno típico en el que se aplican técnicas de NLP.

    En el algoritmo Node2Vec las palabras corresponden a los nodos de la red, y se generan secuencias (secuencias de nodos) via caminatas aleatorias en la gráfica. Se realizan caminatas aleatorias para un número predefinido de pasos para posteriormente construir las oraciones de estas caminatas. Considerando la siguiente gráfica, algunas posibles caminatas de tamaño 4 serían : $A \rightarrow B \rightarrow C \rightarrow B, B \rightarrow D \rightarrow C \rightarrow B$, y $C \rightarrow B \rightarrow D \rightarrow C$.




    $\Theta(\ln n)$
    """)


@app.cell(hide_code=True)
def _(mo):
    img = mo.image(
        src="https://github.com/milocortes/2050_pathways/blob/main/images/red.png?raw=true",
        alt="Logo de Marimo",
        width=500,
        height=300,
        rounded=True,
        caption="Caminatas aleatorias en una gráfica dirigida. Tomado de Mining Complex Networks, 2nd Edition",
    )
    mo.hstack([img], justify="center")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Specifically, given a random walk $\mathcal{W}=\left(v_{\pi(1)}, \ldots, v_{\left.\pi_{( } k\right)}\right)$ of length $k$ starting at node $v \in \mathcal{V}$, the objective is to maximize the likelihood of observing node $v_{\pi(i)}$ given node $v$. This objective can be efficiently trained via stochastic gradient descent in a contrastive learning scenario

    \begin{equation}
    \mathcal{L}=\sum_{w \in \mathcal{W}}-\log \left(\sigma\left(\mathbf{E}_s^{\top} \mathbf{E}_t\right)\right)+\sum_{w \sim \mathcal{V} \backslash \mathcal{W}}-\log \left(1-\sigma\left(\mathbf{E}_s^{\top} \mathbf{E}_t\right)\right),
    \end{equation}

    in which non-existent walks (so called negative examples) are sampled and trained jointly, and $\sigma$ denotes the sigmoid function. Noteworthy, the dot-product $\mathbf{z}_v^{\top} \mathbf{z}_w$ between the embeddings is usually used to measure similarity, but other similarity measures are applicable as well.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Node2Vec considera una caminata aleatoria parametrizada. Dependiendo de esta parametrización, las caminatas son sesgadas a dos casos:
    - **Breadth-First Search (BFS)** : Las caminatas tienden a permanecer cerca del nodo inicial, imitando al algoritmo **BFS**.
    - **Depth-First Search (DFS)**: Las caminatas tienden a alejarse del nodo inicial, imitando el algoritmo **DFS**.

    Las caminatas DFS tienden a preservar la vecindad de un nodo desde una perspectiva macro, mientras que el BFS busca preservar la perspectiva micro. La usuaria puede configurar el algoritmo entre estos dos extremos modificando los parámetros de Node2Vec, según lo requiera una aplicación determinada.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Construcción del Espacio Latente del Espacio-Producto con el algoritmo Node2Vec
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El **Espacio-Producto** es una visualización que representa la interconexión entre productos, basada en las similitudes del conocimiento técnico (know-how) necesario para producirlos. El espacio-producto visualiza las trayectorias que los países pueden seguir para diversificarse. Los productos aparecen vinculados según su proximidad entre sí, la cual se determina a partir de la probabilidad de que ambos productos sean exportados conjuntamente.

    El espacio producto detalla la interconexión de cerca de 900 productos, organizados en sectores codificados por colores, a partir de datos reales sobre la diversificación económica de diversos países en los últimos 50 años. Es posible situar a un país dentro de este espacio basándose en su cesta de exportaciones; esto permite comprender qué es capaz de producir, qué otros productos se encuentran **cerca** —es decir, a poca distancia en términos de capacidades técnicas— y definir trayectorias hacia la diversificación industrial. El análisis de los datos históricos de exportación revela cómo funciona la diversificación en la práctica: los países evolucionan desde lo que ya saben hacer hacia actividades cercanas o relacionadas, lo que se denomina **lo adyacente posible**.

    La configuración irregular de este espacio implica que la diversificación no ocurre de manera uniforme; los países situados en la zona central —donde el espacio es más denso— disponen de muchas más oportunidades de diversificación que aquellos ubicados en la periferia. Los productos situados en la periferia requieren conocimientos técnicos difíciles de transferir a otras industrias; por ejemplo, el cultivo de café o la extracción de petróleo implican un saber hacer poco versátil. En cambio, la capacidad para fabricar camisas de hombre puede facilitar la producción de otras prendas (como pantalones de mujer), aunque guarda poca relación con la fabricación de maquinaria pesada o productos químicos.

    El espacio producto permite predecir la evolución industrial de un país y ofrecer recomendaciones sobre qué productos priorizar, considerando tres criterios: una mayor complejidad económica (asociada a salarios más altos), una menor distancia (aprovechando los conocimientos técnicos ya existentes para reducir riesgos) y un mayor potencial de diversificación futura (al abrir la puerta a nuevos productos **adyacentes**).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Del Espacio Producto a Espacio Latente

    Para extraer información estructural del Espacio Producto a un espacio de menor dimensión (espacio latente o espacio de embedding) usaremos el algoritmo Node2Vec. Se configura el algoritmo para que la dimensión del embedding sea de 128. Así, transformamos el espacio producto en una representación matricial de 865 filas, cada una representando un nodo de la red, y 128 columnas, cada una representando la dimensión del embedding. La representación vectorial de los productos facilitará los cálculos para la construcción de indicadores de intensidad de especialización de los paises dada su especialización relativa ($RCA$).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Taxonomía de estructuras productivas

    Se solicita clasificar las economías de LAC en 3-4 arquetipos comparables dada su especialización de exportación (por ejemplo, agricultural commodity, mineral commodity, manufacturing and oil exporters) usando sus ventajas comparativa revelada.

    Para esto, es preciso ponderar las ventajas comparativas reveladas de los paises a nivel agregado, por grupo de productos. Hasta este punto contamos con la representación vectorial de los productos. El siguiente paso consiste en agregar estos vectores de productos a nivel de grupo.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Agregación de palabras a documentos

    Esta es una tarea frecuente en NLP, donde se calcula un conjunto de vectores de palabras para cada palabra del diccionario (*word embeddings*). El siguiente paso consiste en agregar estos vectores de palabras a nivel de documento.

    Seegmiller (2023) propone construir esta agregación al representar el documento como un vector denso $X_i$ al calcular el promedio ponderado de los vectores de palabras que pertenecen a cada documento $x_k \in A_i$ :  

    \begin{equation}
    X_i=\sum_{x_k \in A_i} w_{i, k} x_k .
    \end{equation}

    este enfoque es sensible a la elección de los ponderedores $w_{i,k}$ con el objetivo de enfatizar palabras importantes en el documento.


    Un enfoque común para seleccionar estos pesos es mediante *term-frequency-inverse-document-frequency (TF-IDF)*

    \begin{equation}
    w_{i, k} \equiv T F_{i, k} \times I D F_k .
    \end{equation}

    El primer componente del peso, term frecuency (TF), se define como:

    \begin{equation}
    T F_{i, k}=\frac{c_{i, k}}{\sum_j c_{i, j}},
    \end{equation}

    donde $c_{i,k}$ denota el conteo de la $k$-ésima palabra en el documento $i$, esto es, una medida de su importancia relativa dentro del documento.

    Seegmiller, B., Papanikolaou, D., & Schmidt, L. D. (2023). Measuring document similarity with weighted averages of word embeddings. Explorations in Economic History, 87, 101494.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La inverse-document frequency es :

    \begin{equation}
    I D F_k=\log \left(\frac{\# \text { of documents in sample }}{\# \text { of documents that include term } k}\right) .
    \end{equation}

    $IDF_k$ mide la capacidad informativa del término $k$ al subestimar palabras comunes que aparecen en muchos documentos ya que estos resultan menos indicativos del contenido de cualquier documento individual.

    En suma, la ecuación otorga mayor peso a las palabras que son importantes para un documento (términos que aparecen con relativa frecuencia dentro de un documento determinado) y que son relativamente poco comunes (términos que no aparecen con frecuencia en el conjunto de todos los documentos).

    Por tanto, dos documentos serán similares si emplean muchas palabras estrechamente relacionadas pero relativamente poco frecuentes. Si los documentos provienen de dos fuentes distintas —y, por consiguiente, utilizan un vocabulario diferente—, podría resultar razonable estimar los pesos IDF por separado para cada grupo de documentos.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Agregación de vectores de productos a grupos de productos

    Se propone construir un indicador que agrupe las especializaciones relativas de los productos que exportan los países para medir la intensidad de especialización a nivel del grupo.

    Representaremos un la intensidad de especialización de un grupo $i$ para el país $c$ como un la norma de un vector vector denso $X_{c,i}$ el cual es un promedio ponderado de los vectores de productos que pertenecen a cada grupo $x_p \in A_i$

    \begin{equation}
    X_{c,i}=\lVert \sum_{x_p \in A_i} w_{c, p} x_p \rVert.
    \end{equation}


    Los ponderadores $w_{c,p}$ se construyen considerando tres factores:

    \begin{equation}
    w_{i, p} \equiv RCA_{c,p} \times PCI_p \times  GMC_{c,p}
    \end{equation}

    Donde:
    - La ventaja comparativa revelada, $RCA_{c,p}$, del país $c$ para el producto $p$,
    - La complejidad del producto $PCI_p$,
    - La proporción del producto exportado por el país con respecto a las exportaciones mundiales de dicho producto, *Global Market Share*, $GMS_{c,p}$.

    El $RCA_{c,p}$ se utiliza para determinar la intensidad de los productos en los que cada país es competitivo, el $PCI_p$ pondera la complejidad de estos y el global market share pondera la importancia de las exportaciones del producto con respecto a su demanda mundial.

    El indicador es reescalado entre 0 y 1, donde valores cercanos a 1 significan una mayor intensidad de especialización del país en el grupo de productos.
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
def _():
    #umap_layout
    return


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
    #rca
    return (rca,)


@app.cell
def _(pl, rca):
    rca_pivot = rca.with_columns(
        (pl.col("pci") - pl.col("pci").min()) / (pl.col("pci").max() - pl.col("pci").min())
    ).with_columns(
        export_rca = pl.col("export_rca")*pl.col("global_market_share")*pl.col("pci")
        #export_rca = (pl.col("export_rca")*(1 + pl.col("export_rca")))*pl.col("global_market_share")*pl.col("pci")
    ).pivot(
        "product_hs92_code", 
        index="country_iso3_code", 
        values="export_rca"
    ).fill_null(0.0).sort("country_iso3_code")
    #rca_pivot
    return (rca_pivot,)


@app.cell
def _():
    return


@app.cell
def _(pl):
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

    #rca.select("country_iso3_code", "product_hs92_code", "export_rca").group_by("country_iso3_code", maintain_order=True).agg(
    #    **group_describe("export_rca")
    #)
    return


@app.cell
def _():
    #rca.select(
    #    "country_iso3_code", "product_hs92_code", "export_rca", "pci"
    #).with_columns(
    #    (pl.col("pci") - pl.col("pci").min()) / (pl.col("pci").max() - pl.col("pci").min())
    #).with_columns(
    #    rca_ajustado = pl.col("export_rca")*pl.col("pci")
    #)
    return


@app.cell
def _():
    #rca.select(
    #    "country_iso3_code", "product_hs92_code", "export_rca", "pci"
    #).with_columns(
    #    export_rca = pl.when(
    #        pl.col("export_rca")>=1.0
    #    ).then(1.0).otherwise(0.0)
    #)
    return


@app.cell
def _():
    #rca_pivot
    return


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
    #design_mat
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

    #lall_hs92_ldc_code
    return (lall_hs92_ldc_code,)


@app.cell
def _(engine):
    lall_diccionario = engine.sql('SELECT * FROM "silver"."lall_diccionario"').pl()
    #lall_diccionario
    return (lall_diccionario,)


@app.cell
def _(lall_diccionario, lall_hs92_ldc_code):
    lall_hs92_ldc_broader = lall_hs92_ldc_code.join(
        lall_diccionario, 
        on = "ldc_code"
    ).drop("ldc_code", "label")
    #lall_hs92_ldc_broader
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
    #intensidad_design_mat
    return (intensidad_design_mat,)


@app.cell
def _():
    #np.apply_along_axis(
    #    np.linalg.norm, 
    #    1, 
    #    intensidad_design_mat.drop("country_iso3_code", "label_broader").to_numpy()
    #)
    return


@app.cell
def _():
    return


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
    #intensidad_design_mat_norma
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
    #intensidad_cluster_sp_norma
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
    #intensidad_cluster_hs92_norma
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
