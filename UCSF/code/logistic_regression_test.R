library(yarrr)
head(diamonds)


#mymodel = glm(preterm ~ df[[i + 1]], data = df, family = 'binomial')



# Create a binary variable indicating whether or not
#   a diamond's value is greater than 190
diamonds$value.g190 <- diamonds$value > 190

# Conduct a logistic regression on the new binary variable
mymodel = glm(formula = value.g190 ~ weight + clarity + color,
                   data = diamonds,
                   family = binomial)

tmp = cbind(exp(coef(mymodel)), exp(confint.default(mymodel)), coef(summary(mymodel))[,4])[2,]
names(tmp) = c('or', 'or_lower', 'or_upper', 'pval')
head(tmp)
#or_tmp[[i]] = tmp