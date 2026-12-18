import io
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from housing import train

st.set_page_config(page_title='House Price Prediction — Hamza Kiry',page_icon='🏠',layout='wide')
st.title('House Price Prediction')
st.caption('Hamza Kiry · Projet académique 2025 · Améliorations méthodologiques en décembre 2026')
st.write('Explorer les données immobilières, comparer des modèles de régression et examiner leurs erreurs sur des données réservées au test.')
st.info('Les données d’origine ne sont pas incluses dans le dépôt. Importez votre fichier CSV pour lancer une évaluation. Les résultats de cette nouvelle version restent à mesurer sur ce jeu de données.')
file=st.file_uploader('Importer le fichier CSV du projet',type=['csv'])
if file is None:
    st.subheader('Un parcours en quatre étapes')
    for text in ['1. Vérifier les données et les colonnes disponibles.','2. Comparer régression linéaire, Ridge et forêt aléatoire sur les données d’entraînement.','3. Évaluer le modèle retenu et une référence médiane sur le jeu de test.','4. Explorer les erreurs et essayer une estimation pédagogique.']:st.write(text)
    st.subheader('Une comparaison reproductible')
    a,b,c=st.columns(3)
    with a:
        st.markdown('**Trois modèles**')
        st.write('Régression linéaire, Ridge et forêt aléatoire.')
    with b:
        st.markdown('**Une évaluation réservée**')
        st.write('Validation croisée sur l’entraînement, puis jeu de test séparé.')
    with c:
        st.markdown('**Des erreurs interprétables**')
        st.write('MAE, RMSE, R² et comparaison au prix médian.')
    with st.expander('Colonnes et unités attendues'):
        st.code('price, bedrooms, bathrooms, sqft_living, sqft_lot, floors, city, statezip')
    st.caption('price est obligatoire ; les autres variables sont utilisées lorsqu’elles sont disponibles. Les surfaces attendues par ce schéma sont en pieds carrés. La devise doit être confirmée depuis la source du fichier.')
    st.stop()
raw=file.getvalue()
if len(raw)>10_000_000:st.error('Fichier trop volumineux pour cette démonstration locale (10 Mo maximum).');st.stop()
try:frame=pd.read_csv(io.BytesIO(raw))
except Exception:st.error('CSV illisible. Vérifiez le séparateur et l’encodage.');st.stop()
st.subheader('Données importées')
st.write(f'{len(frame):,} lignes · {len(frame.columns)} colonnes')
# Addresses and individual transaction rows are not displayed in the interface.
summary=frame.select_dtypes(include='number').describe().T
st.dataframe(summary,use_container_width=True)
st.caption('Les adresses ne sont pas affichées. Les données restent dans la session de cette application locale.')
if st.button('Comparer les modèles',type='primary'):
    try:
        with st.spinner('Validation croisée et entraînement en cours…'):st.session_state['run']=(raw,train(frame))
    except (ValueError,TypeError) as error:st.error(str(error))
if 'run' not in st.session_state or st.session_state['run'][0]!=raw:st.stop()
model,report,diagnostic,X_train=st.session_state['run'][1]
st.subheader('Comparaison sur les données d’entraînement')
st.dataframe(pd.DataFrame(report['validation']).rename(columns={'model':'Modèle','cv_mae':'MAE de validation','cv_mae_std':'Écart entre les plis'}),use_container_width=True,hide_index=True)
st.write('Modèle retenu : **'+report['selected_model']+'** — sélection par validation croisée, avant consultation du jeu de test.')
a,b,c=st.columns(3)
for col,key in zip([a,b,c],['MAE','RMSE','R2']):col.metric(key,f"{report['test_metrics'][key]:,.3f}")
st.caption('MAE et RMSE dans l’unité du prix fourni ; R² peut être négatif. Ces scores concernent uniquement le jeu de test de ce fichier.')
st.write('Référence simple (prix médian d’entraînement) :',report['baseline_test_metrics'])
st.write(f"Données utilisées : {report['rows_used']} · lignes écartées : {report['rows_removed']} · entraînement : {report['train_rows']} · test : {report['test_rows']}")
st.caption(report['split'])
fig,axes=plt.subplots(1,2,figsize=(11,4))
axes[0].scatter(diagnostic.actual,diagnostic.predicted,s=12,alpha=.5);bounds=[min(diagnostic.actual.min(),diagnostic.predicted.min()),max(diagnostic.actual.max(),diagnostic.predicted.max())];axes[0].plot(bounds,bounds,'--',color='grey');axes[0].set(xlabel='Prix observé',ylabel='Prix estimé',title='Observé / estimé')
axes[1].scatter(diagnostic.predicted,diagnostic.residual,s=12,alpha=.5);axes[1].axhline(0,color='grey',linestyle='--');axes[1].set(xlabel='Prix estimé',ylabel='Erreur (observé − estimé)',title='Analyse des erreurs');fig.tight_layout();st.pyplot(fig);plt.close(fig)
st.download_button('Télécharger le rapport de résultats',json.dumps(report,ensure_ascii=False,indent=2),'metrics.json','application/json')
st.subheader('Essayer une estimation pédagogique')
st.caption('Valeurs proposées : médianes ou modalités des données d’entraînement. Le modèle ne fournit pas une expertise immobilière.')
with st.form('prediction'):
    inputs={}
    for name in report['numeric']:
        series=X_train[name].dropna();value=float(series.median()) if len(series) else 0.
        inputs[name]=st.number_input(name,value=value)
    for name in report['categorical']:
        choices=sorted(X_train[name].dropna().unique().tolist());inputs[name]=st.selectbox(name,choices)
    submit=st.form_submit_button('Estimer')
if submit:
    outside=[name for name in report['numeric'] if inputs[name]<X_train[name].min() or inputs[name]>X_train[name].max()]
    if outside:st.warning('Valeurs en dehors des observations d’entraînement : '+', '.join(outside))
    value=float(model.predict(pd.DataFrame([inputs]))[0])
    if not np.isfinite(value) or value<=0:st.warning('Estimation non exploitable pour ces valeurs.')
    else:st.success(f'Estimation pédagogique : {value:,.0f} (unité monétaire du fichier)')
