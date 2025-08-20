import pandas as pd
import geopandas as gpd

geoInfo = gpd.read_file("c_05mr24.shp")
geoInfoDatFrame = pd.DataFrame(geoInfo[["FIPS", "TIME_ZONE", "LON", "LAT"]])
geoInfoDatFrame["FIPS"] = pd.to_numeric(geoInfoDatFrame["FIPS"])

geoInfoCollapsed = geoInfoDatFrame.groupby("FIPS").agg({"TIME_ZONE": "first", "LON": "mean", "LAT": "mean"}).reset_index()

print(geoInfoCollapsed)