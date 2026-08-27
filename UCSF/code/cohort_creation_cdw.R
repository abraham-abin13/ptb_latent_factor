# cohort creation via CDW birthfact table

library(DBI)
library(odbc)
library(dplyr)
library(readr)
library(glue)
library(haven)
library(lubridate)
base_dir <<- 'Z:\\Birth_IRB1722929/projects/ptb_diagnoses/'
data_dir<<- paste0(base_dir, 'data/')

csv_write = function(df, dfname) {
  write.csv(df, file = paste0(data_dir, Sys.Date(), '_', dfname, '.csv'), row.names = F)
}

con <- dbConnect(odbc::odbc(),
                 Driver = "ODBC Driver 17 for SQL Server",
                 #Database = "omop_deid",
                 Server = "QcDidDwDb001.ucsfmedicalcenter.org",
                 Trusted_Connection = "yes",
                 #Port = 1433
)
sqlstring = 'SELECT DeidLds, BirthKey, MotherPatientKey, MotherPatientDurableKey, 
  BabyPatientKey, BabyPatientDurableKey, DeliveringProviderKey, 
  DeliveringProviderDurableKey, DeliveringProviderSourceDataDurableKey, 
  DeliveryDepartmentKey, BabyEncounterKey, MotherEncounterKey, 
  PregnancyKey,BirthDateKey,BirthInstant, MotherAgeKey, BirthEpicId, 
  DeliveryMethod, LivingStatus, AdoptionType, PlacentaMethod, 
  GestationalAgeDays, MultipleDeliveryCount, MultipleDeliveryOrder, 
  BirthWeight, BabyInpatientLengthOfStayInDays, SpontaneousVaginalDelivery, 
  InductionUsed, BornAlive, EssentialDeliveryDocumentationComplete, 
  Count, _IsInferred, _IsDeleted, LaborType
  FROM CDW_NEW.deid.BirthFact'
allbirths = dbGetQuery(con, sqlstring)

# restrict to valid pregnancy ID
births = allbirths[!(allbirths$PregnancyKey %in% c('-1', '-3')), ]

# restrict to known gestational age
births = births[!is.na(births$GestationalAgeDays),]

# restrict to singletons
births = births[births$MultipleDeliveryCount == 1, ]

# restrict to first pregnancy 
pregnancy_key = unique(list(births$PregnancyKey)[[1]])
pregnancy_key = pregnancy_key[!sapply(pregnancy_key, is.na)]

sqlstring = glue::glue_sql(
  "SELECT PregnancyKey, PatientKey, EpisodeKey, EpisodeStartDateKey,
    PregnancyEpicId, PregnancyGravidaCount, PregnancyParaCount
    FROM CDW_NEW.deid.PregnancyFact
    WHERE PregnancyKey IN ({pregnancy_key*})", .con = con)
pregnancies = dbGetQuery(con, sqlstring)

preg_first = pregnancies %>% filter(PregnancyParaCount == 0 & PregnancyGravidaCount <=1)
births = merge(births, preg_first, by = 'PregnancyKey')

# write file, then move to main.R
csv_write(births, 'cohort_cdw')
