# DATA SOURCES

Raw data are not redistributed. Obtain each source from its provider (URL below; licence as recorded in `config/sources.yaml`; `python main.py BRA --all` acquires them by code and records the sha256 and the access date in `SOURCE.json` next to each file).

## External inputs

| id | licence (as recorded) | licence page read 2026-11-18 |
|---|---|---|
| gem_gipt | CC BY 4.0 (Global Energy Monitor tracker data, unless otherwise noted; attribution elements are in the downloa | not confirmed: CC BY 4.0 |
| aneel_siga | Open Data Commons Open Database License (ODbL) | confirmed: ODbL (CKAN license_id) |
| natural_earth | Public domain; no attribution required | confirmed: public domain |
| gadm41 | Free for academic and non-commercial use; redistribution or commercial use not allowed without permission; map | confirmed: academic and non-commercial use only |
| emdat_ibtracs | EM-DAT: database licence agreement and citation policy of CRED (registration required); IBTrACS: NOAA NCEI arc | confirmed: licence agreement of CRED (registration) |
| aqueduct40 | CC BY 4.0 | not confirmed: CC BY 4.0 |
| hydrobasins | HydroSHEDS licence agreement: free for scientific, educational and commercial use; redistribution terms in the | confirmed: HydroSHEDS licence |
| isimip3b_climate | CC BY 4.0 (per the ISIMIP catalogue; each file lists its rights) | confirmed: CC BY 4.0 |
| w5e5 | CC0 1.0 (per the ISIMIP catalogue) | confirmed: CC0 1.0 (DOI record of W5E5 v2.0) |
| isimip_b12 | CC BY 4.0 (water outputs and bias-adjusted inputs, per the catalogue); CC0 for W5E5-based inputs | confirmed: CC BY 4.0 |
| ons_ena | Creative Commons Attribution (CC BY), as declared in the ONS CKAN package | confirmed: CC BY (CKAN license_id) |
| ons_capacidade | Creative Commons Attribution (CC BY), as declared in the ONS CKAN package capacidade-geracao | confirmed: CC BY (CKAN license_id) |
| dgeg_ren | not registered | not confirmed: no licence page to read (source not ported or no terms page) |
| epe | public publication of the provider; terms of use page not found (404 on 2026-11-17): not established | not confirmed: no licence page to read (source not ported or no terms page) |
| w5e5_pm | CC0 1.0 (ISIMIP3a input data; Lange et al. 2021, W5E5 v2.0, doi:10.48364/ISIMIP.342217) | confirmed: CC0 1.0 (DOI record of W5E5 v2.0) |

## Files acquired by code

| key | group | URL | licence |
|---|---|---|---|
| ons_capacidade_geracao_parquet | ons | https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/capacidade-geracao/CAPACIDADE_GERACAO.parquet | ONS Dados Abertos; termos de uso a confirmar pelo autor (O65) |
| ons_capacidade_geracao_csv | ons | https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/capacidade-geracao/CAPACIDADE_GERACAO.csv | ONS Dados Abertos; termos de uso a confirmar pelo autor (O65) |
| ons_capacidade_geracao_dicionario | ons | https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/capacidade-geracao/DicionarioDados_Capacidade_Instalada_Geracao.pdf | ONS Dados Abertos; termos de uso a confirmar pelo autor (O65) |
| ons_ena_diario_subsistema_{ANO} | ons | https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/ena_subsistema_di/ENA_DIARIO_SUBSISTEMA_{ANO}.csv | ONS Dados Abertos; termos de uso a confirmar pelo autor (O65) |
| epe_ben_sintese_2026 | epe | https://www.epe.gov.br/sites-pt/publicacoes-dados-abertos/publicacoes/PublicacoesArquivos/publicacao-975/topico-847/BEN_S%C3%ADntese_2026_PT.pdf | EPE, publicacao publica do provedor; termos de uso a confirmar pelo autor |
| epe_ben_2025_relatorio | epe | https://www.epe.gov.br/sites-pt/publicacoes-dados-abertos/publicacoes/PublicacoesArquivos/publicacao-885/topico-771/Relat%C3%B3rio%20Final_BEN%202025.pdf | EPE, publicacao publica do provedor; termos de uso a confirmar pelo autor |
| epe_anuario_2025_factsheet | epe | https://www.epe.gov.br/sites-pt/publicacoes-dados-abertos/publicacoes/PublicacoesArquivos/publicacao-160/topico-168/anuario-factsheet.pdf | EPE, publicacao publica do provedor; termos de uso a confirmar pelo autor |
| ne_10m_coastline | naturalearth | https://naciscdn.org/naturalearth/10m/physical/ne_10m_coastline.zip | Natural Earth, public domain (https://www.naturalearthdata.com/about/terms-of-us |
| ne_10m_rivers_lake_centerlines | naturalearth | https://naciscdn.org/naturalearth/10m/physical/ne_10m_rivers_lake_centerlines.zip | Natural Earth, public domain (https://www.naturalearthdata.com/about/terms-of-us |
| gadm41_BRA | gadm | https://geodata.ucdavis.edu/gadm/gadm4.1/gpkg/gadm41_BRA.gpkg | GADM: academic and non-commercial use; redistribution or commercial use not allo |
| hybas_sa_lev06_v1c | hydrobasins | https://data.hydrosheds.org/file/hydrobasins/standard/hybas_sa_lev06_v1c.zip | HydroSHEDS licence agreement (https://www.hydrosheds.org/products/hydrobasins):  |
| hybas_as_lev06_v1c | hydrobasins | https://data.hydrosheds.org/file/hydrobasins/standard/hybas_as_lev06_v1c.zip | HydroSHEDS licence agreement (https://www.hydrosheds.org/products/hydrobasins) |
| hybas_eu_lev06_v1c | hydrobasins | https://data.hydrosheds.org/file/hydrobasins/standard/hybas_eu_lev06_v1c.zip | HydroSHEDS licence agreement (https://www.hydrosheds.org/products/hydrobasins) |
| aqueduct40_zip | aqueduct | https://files.wri.org/aqueduct/aqueduct-4-0-water-risk-data.zip | CC BY 4.0 (WRI Aqueduct 4.0; docs/refs/aqueduct40_data_dictionary.md) |
