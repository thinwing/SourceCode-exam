import pandas as pd
import geopandas as gpd

# Read the CSV files
educationData = pd.read_csv("Education.csv", skiprows=3)
demographicData = pd.read_csv("cc-est2019-alldata.csv", encoding='latin-1')
# electionResults = pd.read_csv("County-Table 1.csv", skiprows=1)
electionResults = pd.read_csv("County-Table 1.csv")
employmentData = pd.read_csv("Unemployment.csv", skiprows=4)
electionResultsPrev = pd.read_csv("countypres_2000-2016.tab", sep="\t")
electionResults2 = pd.read_csv("countypres_2000-2020.tab", sep="\t")

# Extract relevant columns from electionResults
electionResults.columns = electionResults.columns.astype(str).str.strip()

# Print the columns to verify
print("Columns after stripping whitespace:")
print(electionResults.columns)

# Check if the specified columns exist in the dataframe
required_columns = ['County', 'State', 'Biden.1', 'FIPS']
for col in required_columns:
    if col not in electionResults.columns:
        print(f"Column '{col}' is not in the dataframe")

# Select relevant columns
try:
    electionDat = electionResults[['County', 'State', 'Biden.1', 'FIPS']]
    print("Selected columns successfully")
except KeyError as e:
    print(f"Error selecting columns: {e}")

# Display the first few rows of the selected data
print(electionDat.head())


# Calculate FIPS for demographicData
demographicData["FIPS"] = demographicData["STATE"] * 1000 + demographicData["COUNTY"]

# Get ethnic and sex make-up of population in each county
demographicCharsToUse = ["STATE", "COUNTY", "STNAME", "CTYNAME", "YEAR", "AGEGRP", "TOT_MALE", "TOT_FEMALE", "BAC_MALE",
                         "BAC_FEMALE", "IAC_MALE", "IAC_FEMALE", "AAC_MALE", "AAC_FEMALE",
                         "NAC_MALE", "NAC_FEMALE", "WAC_MALE", "WAC_FEMALE", "H_MALE", "H_FEMALE", "FIPS", "TOT_POP"]

# Get only 2019 data
demographicDataOneYear = demographicData[(demographicData["YEAR"] == 12) & (demographicData["AGEGRP"] == 0)][demographicCharsToUse]
electionDat["FIPS"] = pd.to_numeric(electionDat["FIPS"])
demographicDataOneYear["FIPS"] = pd.to_numeric(demographicDataOneYear["FIPS"])

# Filter electionDat and demographicDataOneYear by FIPS
electionDat = electionDat[electionDat["FIPS"].isin(demographicDataOneYear["FIPS"])]
demographicDataOneYear = demographicDataOneYear[demographicDataOneYear["FIPS"].isin(electionDat["FIPS"])]

# Calculate totals for each ethnicity
demographicDataOneYear = demographicDataOneYear.sort_values("FIPS")
demographicDataOneYear["ba_tot"] = demographicDataOneYear["BAC_MALE"] + demographicDataOneYear["BAC_FEMALE"]
demographicDataOneYear["ia_tot"] = demographicDataOneYear["IAC_MALE"] + demographicDataOneYear["IAC_FEMALE"]
demographicDataOneYear["aa_tot"] = demographicDataOneYear["AAC_MALE"] + demographicDataOneYear["AAC_FEMALE"]
demographicDataOneYear["na_tot"] = demographicDataOneYear["NAC_MALE"] + demographicDataOneYear["NAC_FEMALE"]
demographicDataOneYear["w_tot"] = demographicDataOneYear["WAC_MALE"] + demographicDataOneYear["WAC_FEMALE"]
demographicDataOneYear["h_tot"] = demographicDataOneYear["H_MALE"] + demographicDataOneYear["H_FEMALE"]

demographicDataOneYear = demographicDataOneYear[["FIPS", "ba_tot", "ia_tot", "aa_tot", "na_tot", "w_tot", "h_tot",
                                                 "TOT_MALE", "TOT_FEMALE", "TOT_POP"]]

# Merge electionDat with demographicDataOneYear
electionDat = electionDat.merge(demographicDataOneYear, on="FIPS")

# Get age make-up of each county
demographicDataJustOneYear = demographicData[demographicData["YEAR"] == 12]
electionDat["age_20To29"] = electionDat["FIPS"].apply(lambda x: demographicDataJustOneYear[(demographicDataJustOneYear["AGEGRP"].isin([5, 6])) & (demographicDataJustOneYear["FIPS"] == x)]["TOT_POP"].sum())
electionDat["age_30To44"] = electionDat["FIPS"].apply(lambda x: demographicDataJustOneYear[(demographicDataJustOneYear["AGEGRP"].isin([7, 8, 9])) & (demographicDataJustOneYear["FIPS"] == x)]["TOT_POP"].sum())
electionDat["age_45To64"] = electionDat["FIPS"].apply(lambda x: demographicDataJustOneYear[(demographicDataJustOneYear["AGEGRP"].isin([10, 11, 12, 13])) & (demographicDataJustOneYear["FIPS"] == x)]["TOT_POP"].sum())
electionDat["age_65plus"] = electionDat["FIPS"].apply(lambda x: demographicDataJustOneYear[(demographicDataJustOneYear["AGEGRP"].isin([14, 15, 16, 17, 18])) & (demographicDataJustOneYear["FIPS"] == x)]["TOT_POP"].sum())

# Get education information for each county
educationData.columns.values[0] = "FIPS"
educationDataToUse = educationData.iloc[:, [0, 40, 41, 42, 43, 44, 45, 46, 47]]

electionDat = electionDat.merge(educationDataToUse, on="FIPS")

# Get household-income information
employmentData.columns.values[0] = "FIPS"
employmentDataToUse = employmentData.iloc[:, [0, 83, 84, 85, 86, 87, 88, 98]]

electionDat = electionDat.merge(employmentDataToUse, on="FIPS")

# Normalize response and features
electionDat["ba_per"] = electionDat["ba_tot"] / electionDat["TOT_POP"]
electionDat["ia_per"] = electionDat["ia_tot"] / electionDat["TOT_POP"]
electionDat["aa_per"] = electionDat["aa_tot"] / electionDat["TOT_POP"]
electionDat["na_per"] = electionDat["na_tot"] / electionDat["TOT_POP"]
electionDat["w_per"] = electionDat["w_tot"] / electionDat["TOT_POP"]
electionDat["h_per"] = electionDat["h_tot"] / electionDat["TOT_POP"]
electionDat["male_per"] = electionDat["TOT_MALE"] / electionDat["TOT_POP"]
electionDat["female_per"] = electionDat["TOT_FEMALE"] / electionDat["TOT_POP"]
electionDat["age_20To29"] = electionDat["age_20To29"] / electionDat["TOT_POP"]
electionDat["age_30To44"] = electionDat["age_30To44"] / electionDat["TOT_POP"]
electionDat["age_45To64"] = electionDat["age_45To64"] / electionDat["TOT_POP"]
electionDat["age_65plus"] = electionDat["age_65plus"] / electionDat["TOT_POP"]

# Get results from the previous election
electionDatPrevElec = electionResultsPrev[(electionResultsPrev["year"] == 2016) & (electionResultsPrev["party"] == "democrat") & (~electionResultsPrev["party"].isna())]
print(electionDatPrevElec.columns)
electionDatPrevElec["FIPS"] = pd.to_numeric(electionDatPrevElec["FIPS"])
electionDatPrevElec = electionDatPrevElec[["FIPS", "candidatevotes"]]

electionDat = electionDat.merge(electionDatPrevElec, on="FIPS")
electionDat.rename(columns={"candidatevotes": "biden2016Votes"}, inplace=True)

# Ensure 'Biden.1' column is of string type
if electionDat['Biden.1'].dtype != 'object':
    electionDat['Biden.1'] = electionDat['Biden.1'].astype(str)

# Replace commas and convert to numeric
#try:
 #   electionDat["biden2020Votes"] = pd.to_numeric(electionDat["Biden.1"].str.replace(",", ""))
  #  print("Converted 'Biden.1' to numeric successfully")
#except Exception as e:
 #   print(f"Error converting 'Biden.1' to numeric: {e}")

# Display the first few rows of the selected data
print(electionDat.head())


#electionDatX = electionResults2[(electionResults2["year"] == 2020) & ((electionResults2["mode"] == "TOTAL") | (electionResults2["mode"] == "ELECTION DAY") | (electionResults2["mode"] == "ELECTION DAY") | (electionResults2["mode"] == "ELECTION DAY") | (electionResults2["mode"] == "ELECTION DAY")) & (~electionResults2["mode"].isna()) & (electionResults2["party"] == "DEMOCRAT") & (~electionResults2["party"].isna())]
electionDatX = electionResults2[(electionResults2["year"] == 2020)  & (~electionResults2["mode"].isna()) & (electionResults2["party"] == "DEMOCRAT") & (~electionResults2["party"].isna())]

electionDatX["county_fips"] = pd.to_numeric(electionDatX["county_fips"])

electionDatX = electionDatX.groupby('county_fips').agg({
    'candidatevotes': 'sum',
    'mode': 'first',
    'party': 'first',
    'year': 'first'
}).reset_index()

electionDatX = electionDatX[["county_fips", "candidatevotes"]]

print(electionDatX)
#
electionDatX.rename(columns={"county_fips": "FIPS"}, inplace=True)

electionDat = electionDat.merge(electionDatX, on="FIPS")
print(electionDat.head())
electionDat.rename(columns={"candidatevotes": "biden2020Votes"}, inplace=True)

electionDat["NormalizedVoteChange"] = (electionDat["biden2020Votes"] - electionDat["biden2016Votes"]) / electionDat["biden2016Votes"]

# Compile final dataset
electionDat.drop(columns=["County", "State"], inplace=True)
electionDat = electionDat.apply(lambda x: x.str.replace(",", "").astype(float) if x.dtype == "object" else x)

# Put the response variable in the first column
electionDat.insert(0, "NormalizedVoteChange", electionDat.pop("NormalizedVoteChange"))

# Add time zone information
geoInfo = gpd.read_file("c_05mr24.shp")
geoInfoDatFrame = pd.DataFrame(geoInfo[["FIPS", "TIME_ZONE", "LON", "LAT"]])
geoInfoDatFrame["FIPS"] = pd.to_numeric(geoInfoDatFrame["FIPS"])

geoInfoCollapsed = geoInfoDatFrame.groupby("FIPS").agg({"TIME_ZONE": "first", "LON": "mean", "LAT": "mean"}).reset_index()

electionDat = electionDat.merge(geoInfoCollapsed, on="FIPS")

electionDat.drop(columns=["Biden.1"], inplace=True)

# Write the final dataset to a CSV file
electionDat.to_csv("ElectionData.csv", index=False)
