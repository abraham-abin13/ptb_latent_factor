pdb_write = pdb %>% dplyr::select( MATUNUM, NBUNUM, DELDATE, MATAGE, RACE, MATDOB,
                                  GAWEEKS, GRAVIDA, PARA, LIVEBIRTH, MATEDUC,
                                  DELDATE, INSURANCE, INSPRIVATE, INSMEDICAL, INSMEDICARE, INSKAISER,
                                  INSOTHER, INSURANCESPEC, PRETERM, R_HYPERTENSION, preeclampsia, DIABETES, 
                                  MATDEATH, VAGDEL, ASTHMA, ANXIETY, LUNG, BIPOLAR, HELLP, PREVPRETERM, NBDEL, SINGLETON)


df_write = merge(mapdf, pdb_write, by = c('MATUNUM', "NBUNUM"))

#df_write = df_write %>% dplyr::select(PDK_mom, PDK_inf, DELDATE) %>% distinct()

df_write = df_write %>% select(-c( MATUNUM, NBUNUM, pdb_mrn, pdb_nbu, new_mrn, new_nbu, mrn_to_map, nbu_to_map))

write.csv(df_write, file = paste(fp_base, 'pdk_from_pdb_', Sys.Date(), '.csv', sep = ''))

pdk_mom = unique(list(mapdf$PDK_mom)[[1]])

pdk_mom = pdk_mom[!sapply(pdk_mom, is.na)]

sqlstring = glue::glue_sql(
  "SELECT P.person_source_value, P.person_id, P.year_of_birth, P.month_of_birth, P.day_of_birth
    FROM omop_deid.omop.person P
    WHERE person_source_value IN ({pdk_mom*})", .con = con)
person_dob = dbGetQuery(con, sqlstring)

head(person_dob)

df_write = merge(df_write, person_dob, by.x = 'PDK_mom', by.y = 'person_source_value')

tmp = merge(mapdf, person_dob, by.x = 'PDK_mom', by.y = 'person_source_value', all.x = T)
