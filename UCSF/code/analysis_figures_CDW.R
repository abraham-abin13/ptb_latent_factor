#===============#
# SETTING UP ####
#===============#

## libraries ####
library(ggplot2)
library(ggrepel)
library(dplyr)
library(tidyr)
library(umap)
library(tibble)
library(stringr)
library(splines)
library(forcats)
library(lubridate)

## functions ####

## directories and file functions ####
base_dir <<- 'Z:\\Birth_IRB1722929/projects/ptb_diagnoses/'
defs_dir <<- paste0(base_dir, 'defs/')
data_dir<<- paste0(base_dir, 'data/')
intermediate_dir <<- paste0(base_dir, 'intermediate/')
image_dir <<- paste0(base_dir, 'images/')
output_dir <<- paste0(base_dir, 'output/')

file_select = function(myfile) {
  # this function picks the most recent file by datestring in the filename
  files = list.files(intermediate_dir, pattern = paste0(myfile, "_[0-9]{4}-[0-9]{2}-[0-9]{2}\\.csv"))
  maxdate = max(do.call(c, lapply(files, function(x) ymd(gsub("[a-zA-Z._]", "", x)))))
  return(paste0(myfile, '_', maxdate, '.csv'))
}

image_name = function(img_name) {return(paste0(image_dir, img_name, '_', Sys.Date(), '.png'))}

csv_write = function(df, dfname) {
  write.csv(df, file = paste0(intermediate_dir, dfname, '_', Sys.Date(), '.csv'), row.names = F)
}

mycolors_light <<- c('#ff8389', '#82cfff')
mycolors_dark <<- c('#fa4d56' , '#33b1ff' )
#====================#
# DATA PROCESSING ####
#====================#

## read in data ####
conds = read.csv(paste0(data_dir, '2023-02-05_conditions_binary.csv'))
births = read.csv(paste0(intermediate_dir, file_select('cohort_firsts')))
phe_defs = read.csv(paste0(defs_dir, 'phecode_definitions1.2.csv'))

#conds = read.csv(paste0(intermediate_dir, file_select('conditions_binary')))
#births = read.csv(paste0(intermediate_dir, file_select('cohort_firsts')))
#phe_defs = read.csv(paste0(defs_dir, 'phecode_definitions1.2.csv'))


# define preterm

births = births %>% mutate(preterm = case_when(GAWEEKS < 37 ~ 1, TRUE ~ 0))
births_columns = colnames(births)[colnames(births) != 'person_id' & colnames(births) != 'preterm']

cohort = merge(births, conds, by.x = 'person_id', by.y = 'person_id')
#cohort$INSPRIVATE = as.factor(cohort$INSPRIVATE)
#cohort$MATEDUC = as.factor(cohort$MATEDUC)

#cohort = cohort %>% mutate(RACE = fct_collapse(fct_explicit_na(RACE, 'unknown'), unknown = c("9", "unknown")),
#                           INSPRIVATE = fct_explicit_na(INSPRIVATE, 'unknown'))

#===============#
# DEMOGRAPHICS ##
#===============#

#table(cohort_all$RACE)
#table(cohort_all$preterm)
#table(cohort$INSPRIVATE)

#=========================#
# ANALYSIS AND FIGURES ####
#=========================#

## ODDS RATIOS ####
### crude odds ratios ####
odds_ratios_calculate = function(df, remove_columns, cohort_name){
  
  print(cohort_name)
  df <- df %>% select(-all_of(remove_columns))
  
  or_crude = vector('list', length = ncol(df) - 1)
  
  for(i in 1:length(colnames(df[,-1]))) {  # this step is slow
    print(i)
    mymodel = glm(preterm ~ df[[i + 1]], data = df, family = 'binomial')
    tmp = cbind(exp(coef(mymodel)), exp(confint.default(mymodel)), coef(summary(mymodel))[,4])[2,]
    names(tmp) = c('or', 'or_lower', 'or_upper', 'pval')
    or_crude[[i]] = tmp
  }
  
  ordf = do.call('rbind', or_crude)
  phestring = colnames(df[-1])
  ordf = as.data.frame(cbind(ordf, phestring))
  or_file = paste0('crude_or_', cohort_name)
  
  #csv_write(ordf, or_file)
  
  ordf <- ordf %>% mutate(phecode = str_sub(phestring, 2))
  ordf = merge(ordf, phe_defs, by = 'phecode')
  ordf$pval = as.numeric(ordf$pval)
  ordf$or = as.numeric(ordf$or)
  ordf$pval_minus_log = -log(ordf$pval)
  ordf = ordf[ordf$pval_minus_log != Inf,]
  
  ordf = ordf[order(ordf$pval_minus_log),]
  ordf <- ordf %>% arrange(desc(pval_minus_log)) %>%
    mutate(labelme = case_when(row_number() < nrow(ordf) * .005 ~ TRUE , TRUE ~ FALSE),
           Delivery = case_when(or < 1 ~ 'Term', TRUE ~ 'Preterm'))
  
  bonf = .05/nrow(ordf)
  bonf_minus_log = -log(bonf)
  
  or_plt = ggplot(aes(x = or, y = pval_minus_log, fill = Delivery), data = ordf) + 
    geom_point(aes(color = Delivery)) + 
    geom_label_repel(aes(label = ifelse(labelme, phenotype, '')), 
                     box.padding = .35,
                     point.padding = .1,
                     min.segment.length = 0,
                     show.legend = F) + 
    #geom_vline(xintercept = 1) + 
    scale_x_log10(breaks = c(10^-4, 10^-2, 1, 10^2, 10^4, 10^6)) + 
    scale_fill_manual(values = mycolors_light) + 
    scale_color_manual(values = mycolors_dark) + 
    ylab('-log(pval)') + 
    xlab('Odds ratio (log scale)') + 
    theme_bw() + 
    theme(text = element_text(size = 15))
  
  plot_name = image_name('crude_odds')
  ggsave(or_plt, filename = plot_name)
  
  return(ordf)
}


odds_df = odds_ratios_calculate(cohort, births_columns, 'test')


## Make a manhattan plot
bonf = .05/nrow(odds_df)
bonf_minus_log = -log(bonf)

plotdf = plotdf[order(-plotdf$pval_minus_log),]
plotdf = plotdf %>% mutate(row_id = row_number())
plotdf = plotdf %>% mutate(labelme = case_when(row_id < 2 ~ TRUE, TRUE ~ FALSE))
pos <- position_jitter(width = 0.3, seed = 2)

myplot = ggplot() + 
  geom_jitter(data = filter(plotdf, row_id > 11), 
              mapping = aes(x = category, y = pval_minus_log, color = category)) + 
  geom_jitter(data = filter(plotdf, row_id <=11),
              mapping = aes(x = category, y = pval_minus_log, color = category),
              position = pos) + 
  geom_text_repel(data = filter(plotdf, row_id <= 11),
                  mapping = aes(x=category, y=pval_minus_log, label = phenotype, color = category),
                  max.overlaps = 100,
                  box.padding = .35,
                  position = pos) +
  #geom_hline(yintercept = bonf_minus_log) +
  theme_bw() + 
  theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust=1), legend.position = "none") 

myplot
ggsave(myplot, filename = image_name('crude_odds_manhattan.png'))
