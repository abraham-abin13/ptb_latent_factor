# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 15:07:04 2025

@author: htakasuka
"""
import analysis_conditions_binary as analysis
import plot_demographics
import plot_latent_factors as lf
import stratify_analysis

import plotly.express as px
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
try:
    from geopy.geocoders import Nominatim
except: print('geopy not imported')

try:
    import pandas_bokeh
    pandas_bokeh.output_notebook()
except: print('pandas_bokeh not imported')
import pgeocode

import plotly.io as pio
ZIPCODES_SF = [94102,94103,94104,94105,94107,94108,94109,94110,94111,94112,94114,94115,94116,94117,94118,94121,94122,94123,94124,94127,94128,94129,94130,94131,94132,94133,94134,94143,94158]

def main() -> None:
    (cohort, birth_column_names,
     phecodes_key, filename) = analysis.obtain_data(base_directory=lf.DIRECTORY,
                                          births_file=f"{lf.DIRECTORY}/data/2025-12-01_births.csv", zipcodes=True)
    zipcode_counts = cohort.ZIPCODE.value_counts().to_frame()
    #df = analysis.define_preterm(df)
    df = stratify_analysis.add_spont_ind_term_column(cohort)
    print(df.shape)
    df = analysis.convert_phecode_to_phenotype(df.T).T[:-22]
    print(df.shape)
    try:
        zipcodes_sf = [str(i) for i in ZIPCODES_SF]
        num_individuals_sf = int(zipcode_counts.loc[zipcodes_sf].sum().iloc[0])
        num_individuals_total = int(zipcode_counts.sum().iloc[0])
        print(f"{analysis.round_sig_figs(num_individuals_sf/num_individuals_total*100, 2)}% or {num_individuals_sf} of "
              f"{num_individuals_total} individuals in the PDB are in SF zipcodes.")
    except KeyError: print("KeyError: None of [Index(['94102',are in the [index]")

    pio.renderers.default='browser'
    plot_violin_zipcode_measures(df)
    plot_violin_zipcode_measures(df, orientation='vertical')
    #plot_us_map_zipcodes_dots(zipcode_counts)
    #plot_california_zipcodes(zipcode_counts)

def plot_violin_zipcode_measures(df, orientation='horizontal'):
    vars = ["Percentage of workers taking public transportation, excluding taxicab (ages 16 and over, ZCTA level)",
    "Median selected monthly owner costs for houses with a mortgage (dollars, ZCTA level)",
    "Percentage of workers with < 15-minute commute time (ages 16 and over, ZCTA level)",
    "Median home value of owner-occupied housing units (dollars, ZCTA level)",
    "Percentage of workers taking a car, truck, or van to work (ages 16 and over, ZCTA level)",
    "Percentage of population with a bachelor's degree (ages 25 and over, ZCTA level)",
    "Median household income for households with a White alone, not Hispanic or Latino householder (dollars, inflation-adjusted to data file year, ZCTA level)",
    "Percentage of population with household income between $25,000 and $49,999 (ZCTA level)",
    "Percentage of population with only high school diploma (ages 25 and over, ZCTA level)",
    "Percentage of population with employer-based health insurance only (ages 64 and below, ZCTA level)"]

    vars = ["Percentage of population reporting some other race alone (ZCTA level)",
    "Percentage of occupied housing units with fuel oil heating (ZCTA level)",
    "Average household size (ZCTA level)",
    "Percentage of population with other private-only health insurance combinations (ages 64 and below, ZCTA level)",
    "Total workers who do not work from home (ages 16 and over, ZCTA level)",
    "Percentage of workers who use public transportation with < 15-minute commute time (ages 16 and over, ZCTA level)",
    "Percentage of population who are not U.S. citizens and entered U.S. before 1990 (ZCTA level)",
    "Percentage of population with Medicare only (ZCTA level)",
    "Percentage of population with direct-purchase and Medicare health insurance (ages 35 and over, ZCTA level)",
    "Percentage of workers walking to work (ages 16 and over, ZCTA level)"
    ]
    vars=["Median income of female population (dollars, ages 15 and over with income in the past 12 months, inflation-adjusted to data file year, ZCTA level)",
    "Median household income (dollars, inflation-adjusted to data file year, ZCTA level)"
    ]
    vars=["Percentage of householders who are Asian alone (ZCTA level)",
          "Percentage of population between 2.00 and 3.99 of the poverty threshold (relevant for health insurance coverage, ZCTA level)",
          "Percentage of female population divorced or separated (ages 15 and over, ZCTA level)",
          "Percentage of workers who use public transportation with 15- to 29-minute commute time (ages 16 and over, ZCTA level)",
          "Median household income for households with a some other race alone householder (dollars, inflation-adjusted to data file year, ZCTA level)",
    "Percentage of children living with grandparent householder whose grandparent is responsible for them: parent present (ZCTA level)"
    ]
    n_rows = 2
    n_cols = 3
    fig, axs = plt.subplots(n_rows, n_cols)
    birthtypes = df["stratify group"].unique()
    for i, var in enumerate(vars):
        col = i%n_cols
        row = i//n_cols
        if i>n_cols*n_rows: break
        data = {}
        for birthtype in birthtypes:
            data[birthtype] = list(df[df["stratify group"]==birthtype][var])
        plot_demographics.plot_box_whisker_violin_ax(data, ax=axs[row, col], xlabel=var[:24]+"\n"+var[24:48]+"\n"+var[48:48+24],
                                                     violin=True, orientation=orientation)
    fig.show()
    plt.show()


def plot_us_map_zipcodes_dots(zipcode_counts: pd.DataFrame):
    nomi = pgeocode.Nominatim('us')
    #edf = pd.read_csv('myFile.tsv', sep='\t',header=None, index_col=False ,names=['colC','zipcode','count'])
    zipcode_counts.index = zipcode_counts.index.map(int).map(str).tolist()
    zipcode_counts['Latitude'] = nomi.query_postal_code(zipcode_counts.index.tolist()).latitude.tolist()
    zipcode_counts['Longitude'] = nomi.query_postal_code(zipcode_counts.index.tolist()).longitude.tolist()

    fig = go.Figure(data=go.Scattergeo(
            lon = zipcode_counts['Longitude'][::-1],
            lat = zipcode_counts['Latitude'][::-1],
            #text = edf['colC'],
            mode = 'markers',
            marker_color = zipcode_counts['count'][::-1],
            ))

    fig.update_layout(
            title = 'colC Distribution',
            geo_scope='usa',
        )

    fig.show()
    #plt.show()
    #mpld3.show()

def plot_california_zipcodes(zipcode_counts: pd.DataFrame):
    zipcode_counts.index.name = 'zipcode'
    zipcode_counts=zipcode_counts.reset_index()
    from urllib.request import urlopen
    import json
    with urlopen('https://raw.githubusercontent.com/OpenDataDE/State-zip-code-GeoJSON/master/ca_california_zip_codes_geo.min.json') as response:
        zipcodes = json.load(response)
    fig = px.choropleth(zipcode_counts,
                        geojson=zipcodes,
                        locations='zipcode',
                        color='count',

                        color_continuous_scale="Blues",
                        #range_color=(1,5),
                        featureidkey="properties.ZCTA5CE10",
                        scope="usa",
                        #labels={'Cluster':'Cluster_Category'}
                              )
    fig.update_layout(margin={"r":0,"t":0,"l":0,"b":0})
    fig.show()

if __name__ == "__main__":
    main()