# BI Dashboard — Flutter App

## ▶ Pour lancer le projet (3 étapes seulement)

### Étape 1 — Ouvrir dans VS Code
File → Open Folder → sélectionne ce dossier `bi_dashboard_app`

### Étape 2 — Dans le terminal VS Code (Ctrl + `)
```bash
flutter pub get
```

### Étape 3 — Lancer
```bash
flutter run
```
Choisis ton appareil quand Flutter te le demande.

---

## ⭐ Configurer tes URLs Power BI

Ouvre : `lib/models/role_config.dart`
Remplace les 3 lignes :
```
powerBiUrl: 'https://app.powerbi.com/VOTRE_URL_ANALYSTE',
powerBiUrl: 'https://app.powerbi.com/VOTRE_URL_ORGANISATEUR',
powerBiUrl: 'https://app.powerbi.com/VOTRE_URL_SPONSOR',
```
par tes vraies URLs Power BI Service.

---

## Structure
```
lib/
├── main.dart
├── models/role_config.dart     ← URLs Power BI ici
└── screens/
    ├── login_screen.dart
    ├── home_screen.dart
    ├── dashboard_screen.dart
    ├── powerbi_screen.dart
    └── profile_screen.dart
```
