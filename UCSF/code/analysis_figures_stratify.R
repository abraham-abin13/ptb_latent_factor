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
base_dir <<- 'C:/Users/hanmo/Documents/GitHub/EHR-preterm-birth/'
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
conds = read.csv(paste0(intermediate_dir, file_select('conditions_binary')))
births = read.csv(paste0(intermediate_dir, file_select('births')))
phe_defs = read.csv(paste0(defs_dir, 'phecode_definitions1.2.csv'))


# define preterm
births = births %>% mutate(preterm = case_when(GAWEEKS < 37 ~ 1, TRUE ~ 0))
births_columns = colnames(births)[colnames(births) != 'person_id_mom' & colnames(births) != 'preterm']

cohort = merge(births, conds, by.x = 'person_id_mom', by.y = 'person_id')
cohort <- cohort %>% rename(person_id = person_id_mom)
cohort$INSPRIVATE = as.factor(cohort$INSPRIVATE)
cohort$MATEDUC = as.factor(cohort$MATEDUC)

cohort = cohort %>% mutate(RACE = fct_collapse(fct_explicit_na(RACE, 'unknown'), unknown = c("9", "unknown")),
                           INSPRIVATE = fct_explicit_na(INSPRIVATE, 'unknown'))
# create three cohorts ####

cohort_all = cohort
cohort_first = cohort[cohort$PARA == 0 & cohort$GRAVIDA == 1,]  # only those with parity of 0 so pregnancy history will not come up
cohort_filtered = cohort %>% select(-c(starts_with('P63'),
                                       starts_with('P64'),
                                       starts_with('P65'),
                                       starts_with('P66'),
                                       starts_with('P67')))

cohorts_list <<- list(cohort_all, cohort_first, cohort_filtered)
df_names <<- c('alldeliveries', 'firstpregnancies', 'alldeliveriesfilteredphecodes')

for (i in 1:length(cohorts_list)) {print(nrow(cohorts_list[[i]]))}

#===============#
# DEMOGRAPHICS ##
#===============#

table(cohort_all$RACE)
table(cohort_all$preterm)
table(cohort$INSPRIVATE)

#=========================#
# ANALYSIS AND FIGURES ####
#=========================#

# repeat the analyses and figures for each of the three cohorts

## DIFFERENCE OF PROPORTIONS ####

difference_proportions = function(df, columns_remove, cohort_name) {
  # TODO: change to label the top .1 or .2%
  df <- df %>% select(-all_of(columns_remove))
  
  pt = df[df$preterm == 1, ]
  ft = df[df$preterm == 0, ]
  
  pt_sum = colSums(pt[,-1])
  ft_sum = colSums(ft[,-1])
  
  t_sum = as.data.frame(rbind(pt_sum, ft_sum))
  t_sum <- tibble::rownames_to_column(t_sum, 'term')
  
  term_df = data.frame(t(t_sum[-1]))
  colnames(term_df) = t_sum[, 1]
  
  term_df <- tibble::rownames_to_column(term_df, 'phecode_string')
  term_df$phecode = str_sub(term_df$phecode_string, 2)
  
  
  term_df = merge(term_df, phe_defs, by = 'phecode')
  
  term_df$frequency = term_df$pt_sum + term_df$ft_sum
  
  
  # Difference of proportions
  term_df <- term_df %>% mutate(f_pt = pt_sum/sum(pt_sum),
                                f_ft = ft_sum/sum(ft_sum),
                                prop_diff = f_pt - f_ft)
  term_df = term_df %>% mutate(labelme = case_when(abs(prop_diff) > .005 ~ TRUE, 
                                                   TRUE ~ FALSE),
                               Delivery = case_when(prop_diff < 0 ~ 'Term',
                                                    prop_diff > 0 ~ 'Preterm'))
  
  #return(term_df)
  prop_plt = ggplot(aes(x = prop_diff, y = frequency, fill = Delivery), data = term_df) + 
    geom_point(aes(color = Delivery)) + 
    geom_label_repel(aes(label = ifelse(labelme, phenotype, '')), 
                     box.padding = .35,
                     point.padding = .1,
                     min.segment.length = 0,
                     show.legend = F) + 
    ylab('Frequency') + 
    xlab('Difference of  proportions') +
    scale_fill_manual(values = mycolors_light) + 
    scale_color_manual(values = mycolors_dark) + 
    theme_bw() + 
    theme(text = element_text(size = 15))
  
  plot_name = image_name(paste0('prop_diff_', cohort_name))
  ggsave(prop_plt, filename = plot_name)
  
}

for (i in 1:length(cohorts_list)){
  difference_proportions(cohorts_list[[i]], births_columns, df_names[[i]])
}

## ODDS RATIOS ####
### crude odds ratios ####
odds_ratios_calculate = function(df, remove_columns, cohort_name){
  
  print(cohort_name)
  df <- df %>% select(-all_of(remove_columns))
  
  or_crude = vector('list', length = ncol(df) - 1)
  print(or_crude)
  
  for(i in 1:length(colnames(df[,-1]))) {  # this step is slow
    print(i)
    mymodel = glm(preterm ~ df[[i + 1]], data = df, family = 'binomial')
    
    quit(save="ask")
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
  
  plot_name = image_name(paste0('crude_or_', cohort_name))
  ggsave(or_plt, filename = plot_name)
}


for (i in 1:length(cohorts_list)) {
  odds_ratios_calculate(cohorts_list[[i]], births_columns, df_names[[i]])
}


## Hannah exploring -------------------------------------------------------------------
df = cohorts_list[[1]]
cohort_name = df_names[1]
remove_columns = births_columns

print(cohort_name)
df <- df %>% select(-all_of(remove_columns))

or_crude = vector('list', length = ncol(df) - 1)

for(i in 1:length(colnames(df[,-1]))) {  # this step is slow
  print(i)
  mymodel = glm(preterm ~ df[[i + 1]], data = df, family = 'binomial')
  #print(summary(mymodel))
  #print(coef(mymodel))
  #print(confint.default(mymodel))
  #print(coef(summary(mymodel))[,4])[2,]
  
  tmp = cbind(exp(coef(mymodel)), exp(confint.default(mymodel)), coef(summary(mymodel))[,4])[2,]
  names(tmp) = c('or', 'or_lower', 'or_upper', 'pval')
  #print(tmp)
  or_crude[[i]] = tmp
  if(i == 20){
    print(or_crude)
    quit(save="ask")}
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

#----------------------------------------------------------------------------------------

### adjusted odds ratios #####


adj_ratios_calculate = function(df, remove_columns, cohort_name){
  
  print(cohort_name)
  df <- df %>% select(-all_of(remove_columns), -person_id)
  
  or_crude = vector('list', length = ncol(df) - 5)
  upperlim = length(colnames(df)) - 5
  
  for(i in 1:upperlim) {
    print(i)
    mymodel = glm(preterm ~ df[[i + 5]] + INSPRIVATE + RACE + MATEDUC + ns(MATAGE, df=3), data = df, family = 'binomial')
    tmp = cbind(exp(coef(mymodel)), exp(confint.default(mymodel)), coef(summary(mymodel))[,4])[2,]
    names(tmp) = c('or', 'or_lower', 'or_upper', 'pval')
    or_crude[[i]] = tmp
  }
  
  ordf = do.call('rbind', or_crude)
  phestring = colnames(df)[-seq(1:5)]
  ordf = as.data.frame(cbind(ordf, phestring))
  or_file = paste0('adj_or_', cohort_name)
  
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
  fname = paste0('aor_df_', cohort_name)
  return(ordf)
  
  
}

adj_col_remove = births_columns[!(births_columns %in% c('MATEDUC', 'INSPRIVATE', 'RACE', 'MATAGE'))]

a = adj_ratios_calculate(cohorts_list[[1]], adj_col_remove, df_names[[1]])
b = a %>% filter( !grepl("P63|P64|P65|P66|P67", phestring))

b <- b %>% arrange(desc(pval_minus_log)) %>%
  mutate(labelme = case_when(row_number() < nrow(b) * .005 ~ TRUE , TRUE ~ FALSE),
         Delivery = case_when(or < 1 ~ 'Term', TRUE ~ 'Preterm'))

bonf = .05/nrow(b)
bonf_minus_log = -log(bonf)


# i did the plots here (outside of the loop) bc I was having permissions issues accessing my folder
# should be able to do it like the previous function.
or_plt = ggplot(aes(x = or, y = pval_minus_log, fill = Delivery), data = b) + 
  geom_point(aes(color = Delivery)) + 
  geom_label_repel(aes(label = ifelse(labelme, phenotype, '')), 
                   box.padding = .35,
                   point.padding = .1,
                   min.segment.length = 0,
                   show.legend = F, 
                   max.overlaps = 15) + 
  geom_hline(yintercept = bonf_minus_log) + 
  scale_x_log10(breaks = c(10^-4, 10^-2, 1, 10^2, 10^4, 10^6)) + 
  scale_fill_manual(values = mycolors_light) + 
  scale_color_manual(values = mycolors_dark) + 
  ylab('-log(pval)') + 
  xlab('Odds ratio (log scale)') + 
  theme_bw() + 
  theme(text = element_text(size = 15))

or_plt

plot_name = image_name(paste0('adj_or_', cohort_name))
ggsave(or_plt, filename = 'Z://Birth_IRB1722929/projects/ptb_diagnoses/images/adjusted_filtered_phecodes.png')
