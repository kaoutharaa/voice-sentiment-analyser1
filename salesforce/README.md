# VoiceCare 360 · Déploiement Salesforce

Ce dossier contient tout ce qu'il faut ajouter à une org Salesforce pour que la console
VoiceCare crée de vrais Cases :

| Élément | Fichier | Rôle |
|---|---|---|
| 10 champs sur Case | `force-app/main/default/objects/Case/fields/` | Consentement, émotion, confiance, risque, motif, segment, action, explication, règles, statut d'approbation |
| Permission set `VoiceCare360` | `force-app/main/default/permissionsets/` | Donne accès en lecture et en écriture à ces champs |
| Flow `VoiceCare High Risk Alert` | `force-app/main/default/flows/` | Quand un Case à risque élevé attend une validation, crée une tâche prioritaire pour le propriétaire du Case |

Durée estimée : 20 à 30 minutes la première fois.

## 1. Créer une org Developer Edition (gratuite)

Inscrivez-vous sur https://developer.salesforce.com/signup, puis validez l'e-mail reçu et
choisissez un mot de passe.

## 2. Installer la CLI Salesforce

```
npm install -g @salesforce/cli
sf --version
```

## 3. Se connecter à l'org

```
sf org login web --alias voicecare
```

Une fenêtre de navigateur s'ouvre : connectez-vous avec le compte créé à l'étape 1.

## 4. Déployer les métadonnées

Depuis le dossier `salesforce` :

```
cd salesforce
sf project deploy start --target-org voicecare
sf org assign permset --name VoiceCare360 --target-org voicecare
```

## 5. Afficher les champs sur la page du Case

1. Dans Salesforce : **Setup → Object Manager → Case → Page Layouts → Case Layout**.
2. Faites glisser une nouvelle **Section** nommée `VoiceCare 360`.
3. Glissez-y les 10 champs qui commencent par `VC`.
4. Cliquez sur **Save**.

## 6. Lancer la démo

Depuis le dossier du projet :

```
streamlit run emotion_app.py
```

1. Ouvrez la page **VoiceCare Console**.
2. Activez **Synchroniser avec Salesforce** dans la barre latérale.
3. Choisissez **Sara Benali**, enregistrez une phrase sur un ton énervé, puis cliquez sur **Analyser l'appel**.
4. Cliquez sur le lien **ouvrir le Case**. Le Case contient l'émotion, le risque, l'explication et l'action proposée.
5. Si le risque est élevé, une tâche « valider l'action proposée » apparaît dans l'onglet Activité (créée par le Flow).
6. Revenez dans la console et cliquez sur **Approuver**. Le champ `VC Approval Status` passe à `Approved` dans Salesforce.

## En cas de problème

| Message | Solution |
|---|---|
| `Salesforce CLI introuvable` | Refaire l'étape 2, puis rouvrir le terminal |
| `Pas de session pour l'org « voicecare »` | Refaire l'étape 3 |
| `INVALID_FIELD` ou `No such column` | Le déploiement de l'étape 4 n'a pas abouti, ou le permission set n'est pas attribué |
| Erreur pendant le déploiement du Flow | Copier le message d'erreur complet pour le corriger |
