library(dplyr)
library(DBI)
library(odbc)
library(glue)
library(lubridate)
library(tidyr)
library(stringr)
library(ggplot2)
library(forcats)
library(splines)

rawdf = read.csv("N://projects/ptb_diagnoses/data/2023-07-18_conditions_raw.csv")
cohort = read.csv('N://projects/ptb_diagnoses/data/2023-07-18_births.csv')
phe_defs= read.csv('N://projects/ptb_diagnoses/defs/phecode_definitions1.2.csv', colClasses = c('phecode'='character'))


cohort = cohort %>% mutate(ptb = case_when(GAWEEKS < 37 ~ 1, TRUE ~ 0),
                               edu = case_when(MATEDUC < 12 ~ 'lt12',
                                               MATEDUC > 12 ~ 'gt12',
                                               MATEDUC == 12 ~ 'eq12',
                                               MATEDUC == '17:more than college' ~ 'gt12',
                                               TRUE ~'unknown'),
                               insurance = case_when(INSPRIVATE == '1:Yes' ~ 'private',
                                                     INSPRIVATE == '0:No' ~ 'public',
                                                     TRUE ~ 'unknown'))

cohort$race9c = factor(cohort$race9c)
cohort$edu = factor(cohort$edu)
cohort$insurance = factor(cohort$insurance)

#cond_occur = list(unique(lbw$condition_occurrence_id))[[1]]

pids = list(unique(rawdf$person_id))[[1]]


con_home_dir = con <- dbConnect(odbc::odbc(),
                                Driver = "ODBC Driver 17 for SQL Server",
                                Server = "QcDidDwDb001.ucsfmedicalcenter.org",
                                Trusted_Connection = "yes",
                                #Port = 1433
)

sqlstring = glue::glue_sql(
  "SELECT  M.person_id, M.measurement_concept_id, M.value_as_number, M.unit_concept_id, M.measurement_date
  FROM OMOP_DEID.omop.measurement M
  WHERE M.person_id IN ({nec_pids*})
  ", .con = con)
tmp = dbGetQuery(con, sqlstring)

length(unique(tmp$person_id))

frequency_measurement_concept_id = as.data.frame(table(tmp$measurement_concept_id))
measurement_concept_id_list = list(unique(frequency_measurement_concept_id$Var1))[[1]]
measurement_concept_id_list = as.numeric(levels(measurement_concept_id_list))[measurement_concept_id_list]
sqlstring = glue::glue_sql("select * FROM OMOP_DEID.omop.concept
  WHERE concept_id IN ({measurement_concept_id_list*})", .con = con)

cond_concepts = dbGetQuery(con, sqlstring)

measurement_concept_name = merge(frequency_measurement_concept_id, cond_concepts, by.x='Var1', by.y='concept_id')
measurements_per_patient = merge(tmp, cond_concepts, by.x='measurement_concept_id', by.y='concept_id')


measurement_subset = c('Clinical Observation','Lab Test')[2]

labs = measurements_per_patient %>%filter(concept_class_id == measurement_subset) #& !is.na(value_as_number) 

length(unique(measurements_per_patient$person_id))
# merge labs with pregnancy data to filter to labs prior to 24 weeks
cohort$weeks_24 = as.Date(cohort$preg_start) %m+% weeks(24)
cohort$trimester1 = as.Date(cohort$preg_start) %m+% weeks(12)
cohort$trimester2 = as.Date(cohort$preg_start) %m+% weeks(27)
cohort_labs = merge(cohort, labs, by.x = 'person_id_inf', by.y = 'person_id')

#cohort_labs = read.csv("//ars-data-01.sde.net.ucsf.edu/MyResearchShared/sirotam1_shared/Birth_IRB1722929/projects/ptb_diagnoses/data/2025-05-14_cohort_labs.csv")
length(unique(cohort_labs$person_id_mom))

blood_type_names = c('Blood product type','Blood product disposition [Type]', 
               'ABO and Rh group [Type] in Blood from Blood product unit',
           'ABO and Rh group [Type] in Blood')
blood_types_per_person = labs%>%filter(concept_name == blood_type_names[3])
blood_types_per_person = drop_na(blood_types_per_person[c('value_as_number', 'person_id')])
blood_types_pid_unique <- blood_types_per_person[!duplicated(blood_types_per_person), ]
blood_types_pid_unique['O+'] = blood_types_pid_unique$value_as_number %in% c( 5100, 5300, 5400, 4900)
blood_types_pid_unique['O-'] = blood_types_pid_unique$value_as_number %in% c( 9500, 9700, 9800, 9300)
blood_types_pid_unique['A+'] = blood_types_pid_unique$value_as_number %in% c( 6200)
blood_types_pid_unique['A-'] = blood_types_pid_unique$value_as_number %in% c(0600)
blood_types_pid_unique['B+'] = blood_types_pid_unique$value_as_number %in% c( 7300)
blood_types_pid_unique['B-'] = blood_types_pid_unique$value_as_number %in% c( 1700)
blood_types_pid_unique['AB+'] = blood_types_pid_unique$value_as_number %in% c( 8400)
blood_types_pid_unique['AB-'] = blood_types_pid_unique$value_as_number %in% c( 2800)
summary = colSums(blood_types_pid_unique)
length(unique(blood_types_pid_unique$person_id))

frequency_labs = as.data.frame(table(labs$concept_name))
frequency_labs = frequency_labs[order(-frequency_labs$Freq),]
write.csv(frequency_labs, file = paste0("//ars-data-01.sde.net.ucsf.edu/MyResearchShared/sirotam1_shared/Birth_IRB1722929/projects/ptb_diagnoses/data/", Sys.Date(), '_', measurement_subset,'_frequency.csv'), row.names = F)
write.csv(cohort_labs, file = paste0("N://projects/ptb_diagnoses/data/", Sys.Date(), '_cohort_', measurement_subset,'.csv'), row.names = F)


#frequency_labs = frequency_labs%>% filter(Freq > 50) #where i left off **********************************


df = df %>% mutate(P288.1 = case_when(person_id_inf %in% lbw$person_id_inf ~ 1,
                                      TRUE ~ 0))

df_birth = df %>% group_by(person_id_mom, person_id_inf) %>% summarize(meanval = mean(value_as_number),
                                                                       stdval = sd(value_as_number),
                                                                       minval = min(value_as_number),
                                                                       maxval = max(value_as_number),
                                                                       nmeas =  n())


df_preg = df %>% select(person_id_mom, person_id_inf, PRETERM, GAWEEKS, P288.1, ptb, edu, insurance, 
                        race9c, INSPRIVATE, MATEDUC, MATAGE) %>% distinct()

df_birth = merge(df_birth, df_preg, by = c('person_id_mom', 'person_id_inf'))

df_birth = df_birth %>% mutate( wbc_cat = case_when(meanval < 4.5 ~ 'low',
                                                    meanval > 11 ~ 'high',                                                    
                                                    TRUE ~ 'normal'),
                                wbc_extreme = case_when(minval < 4.5 & maxval > 11 ~ 'high_low',
                                                        minval < 4.5 ~ 'low',
                                                        maxval > 11 ~ 'high',
                                                        TRUE ~ 'normal'))
df_birth$wbc_cat = fct_relevel(df_birth$wbc_cat, c('normal', 'low', 'high'))
df_birth$wbc_extreme = fct_relevel(df_birth$wbc_extreme, c('normal', 'low', 'high', 'high_low'))

all_cont = glm(ptb ~ ns(meanval) + insurance + edu + race9c + MATAGE, data = df_birth, family = 'binomial')
summary(all_cont)

all_cont_crude = glm(ptb ~ ns(meanval), data = df_birth, family = 'binomial')
summary(all_cont_crude)


all_cat = glm(ptb ~ wbc_cat, data = df_birth, family = 'binomial')
summary(all_cat)

df_low = df_birth %>% filter(P288.1 == 1)
mean(df_low$minval)
sd(df_low$minval)

all_extreme = glm(ptb ~ wbc_extreme + insurance + edu + race9c + MATAGE, data = df_birth, family = 'binomial')
summary(all_extreme)
# alternative model examining extremes

