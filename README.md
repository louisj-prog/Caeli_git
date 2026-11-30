Kort overzicht van de scripts die we op dit moment nodig hebben / gebruiken (op volgorde):



Data scripts:


D1. Inladen van de data, dit is een door Caeli gegeven code waarbij je de MODIS data opslaat als .parquet bestand.

D2. Splitten van Train, validatie en test set. Om data leakage te voorkomen splitten we de data voor het modelleren.

D3. Per orbit defineren we de missende waarde als masker en plakken deze random op een andere orbit.

D4. Plot per dataset van de missende waarden. 


Modellen scripts:


M1. Baseline temporele interpolatie

M2. Baseline ruimtelijke interpolatie

M3. XGBoost model

M4. Light gradient boosting model
