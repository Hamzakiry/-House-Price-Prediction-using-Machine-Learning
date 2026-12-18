# Méthode de la version améliorée

Projet académique initial : 2025. Reprise méthodologique et interface : décembre 2026.

## Constat sur le notebook initial
Le fichier house.csv/data.csv manque dans le dépôt. Certaines cellules ajustent le StandardScaler avant la séparation entraînement/test ; plusieurs filtrages successifs du prix et réutilisations de variables rendent les expériences difficiles à comparer. Les sorties historiques restent conservées dans le notebook, mais ne constituent pas les résultats validés de la nouvelle version.

## Protocole retenu
1. Dédupliquer les lignes exactes et compter les lignes écartées ; conserver les prix strictement positifs et finis. Aucune suppression des 5 % de biens les plus chers.
2. Utiliser une liste explicite de variables numériques et, si elles existent, city et statezip. Les adresses street ne sont pas utilisées comme prédicteurs.
3. Réserver 20 % des données au test avec une graine fixe. Si street est complète, grouper par adresse et localisation disponible afin qu’un même groupe ne soit pas partagé entre entraînement et test. Sans identifiants complets, le rapport signale que ce risque ne peut pas être exclu.
4. Ajuster imputation, normalisation et encodage uniquement à l’intérieur du pipeline. Faire la validation croisée sur les données d’entraînement, avec groupement si applicable.
5. Comparer régression linéaire, Ridge et forêt aléatoire selon la MAE moyenne sur trois plis. Conserver les paramètres explicites dans le code ; pas de recherche exhaustive revendiquée.
6. Évaluer le modèle retenu sur le jeu de test, avec MAE, RMSE et R², ainsi qu’une référence prédisant le prix médian d’entraînement.
7. Examiner les prix observés/estimés et les résidus. Exporter le rapport et l’empreinte du jeu utilisé.

## Interprétation
Les prix sont exprimés dans l’unité du fichier, à confirmer depuis la source d’origine. Le schéma de surface utilise les pieds carrés. La source, la licence et la période de collecte restent à documenter. Une séparation aléatoire ne mesure pas la capacité à prédire le marché futur.

## Résultats
Aucun nouveau score sur données réelles n’est publié tant que le CSV original n’a pas été fourni et exécuté. Les données synthétiques servent uniquement à vérifier le fonctionnement technique.
