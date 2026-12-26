library(duckdb)
library(concordance)

# Use a temporary directory
duckdb(shared_home = FALSE)

# Conexión a duckdb
con <- dbConnect(duckdb(), dbdir = "etl_2050_pathways/2050_pathways.duckdb", read_only = FALSE)

# Carga tabla de clasificación de Lall
lall <- dbGetQuery(con, "SELECT * FROM silver.lall_clasificacion")

# Convierte concordancia Lall SITC 3 a NAICS2017
lall_sitc3_to_hs92 = concord(sourcevar = lall$sitc_rev_3_code,
                         origin = "SITC3", destination = "HS0",
                         dest.digit = 4, all = TRUE)


df_sitc3_to_hs92 = data.frame()

for (clase in lall$sitc_rev_3_code) {
  df = data.frame(lall_sitc3_to_hs92[[clase]])
  df$sitc3 = clase
  df_sitc3_to_hs92 = rbind.data.frame(df_sitc3_to_hs92, df)
}

df_sitc3_to_hs92 = df_sitc3_to_hs92[, c("sitc3", "match", "weight")]
colnames(df_sitc3_to_hs92) = c("sitc3", "hs92", "weight")

# Guardamos cw en duckdb
## Creamos schema cw si no existe
dbExecute(con, "CREATE SCHEMA IF NOT EXISTS cw;")
## Crea tabla en duckdb si no existe
dbExecute(con, "DROP TABLE IF EXISTS cw.lall_hs92;")
dbExecute(con, "CREATE TABLE IF NOT EXISTS cw.lall_hs92 (sitc3 VARCHAR, hs92 VARCHAR, weight REAL)")

## To write a R data frame into DuckDB, use the standard DBI function dbWriteTable(). 
## This creates a table in DuckDB and populates it with the data frame contents. 
dbWriteTable(con, "df_sitc3_to_hs92", df_sitc3_to_hs92, overwrite = TRUE)
#dbGetQuery(con, "SELECT * FROM df_sitc3_to_hs92 LIMIT 10")


## Escribimos los datos de la tabla df_sitc3_to_hs92
## en la tabla df_sitc3_to_hs92 en el schema cw:
dbExecute(con, "INSERT INTO cw.lall_hs92 SELECT * FROM df_sitc3_to_hs92;")

## Eliminamos tabla transferida
dbExecute(con, "DROP TABLE IF EXISTS df_sitc3_to_hs92;")

# Cerramos conexión
dbDisconnect(con)
