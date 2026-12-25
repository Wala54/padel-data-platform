import 'package:flutter/material.dart';

enum UserRole { analyste, organisateur, sponsor }

class StatItem {
  final String label;
  final String value;
  final String change;
  final bool isUp;
  const StatItem({required this.label, required this.value, required this.change, required this.isUp});
}

class RoleConfig {
  final String label;
  final String subtitle;
  final String dashboardTitle;
  final String powerBiUrl; // ← REMPLACE ICI PAR TON URL POWER BI
  final Color primaryColor;
  final Color lightColor;
  final IconData icon;
  final List<StatItem> stats;
  const RoleConfig({
    required this.label, required this.subtitle, required this.dashboardTitle,
    required this.powerBiUrl, required this.primaryColor, required this.lightColor,
    required this.icon, required this.stats,
  });
}

const Map<UserRole, RoleConfig> roleConfigs = {
  UserRole.analyste: RoleConfig(
    label: 'Analyste',
    subtitle: 'Analyse des données',
    dashboardTitle: 'Rapport analytique',
    // ↓ REMPLACE CETTE URL PAR TON VRAI LIEN POWER BI ANALYSTE
    powerBiUrl: 'https://app.powerbi.com/VOTRE_URL_ANALYSTE',
    primaryColor: Color(0xFF185FA5),
    lightColor: Color(0xFFE6F1FB),
    icon: Icons.analytics_outlined,
    stats: [
      StatItem(label: 'Rapports actifs', value: '12', change: '+2 ce mois', isUp: true),
      StatItem(label: 'Datasets', value: '34', change: 'Mis à jour', isUp: true),
    ],
  ),
  UserRole.organisateur: RoleConfig(
    label: 'Organisateur',
    subtitle: "Vue de l'événement",
    dashboardTitle: 'Tableau de bord organisateur',
    // ↓ REMPLACE CETTE URL PAR TON VRAI LIEN POWER BI ORGANISATEUR
    powerBiUrl: 'https://app.powerbi.com/VOTRE_URL_ORGANISATEUR',
    primaryColor: Color(0xFF0F6E56),
    lightColor: Color(0xFFE1F5EE),
    icon: Icons.event_outlined,
    stats: [
      StatItem(label: 'Événements', value: '5', change: '2 à venir', isUp: true),
      StatItem(label: 'Participants', value: '320', change: '+18%', isUp: true),
    ],
  ),
  UserRole.sponsor: RoleConfig(
    label: 'Sponsor',
    subtitle: 'Retour sur investissement',
    dashboardTitle: 'Rapport Sponsor & ROI',
    // ↓ REMPLACE CETTE URL PAR TON VRAI LIEN POWER BI SPONSOR
    powerBiUrl: 'https://app.powerbi.com/VOTRE_URL_SPONSOR',
    primaryColor: Color(0xFF854F0B),
    lightColor: Color(0xFFFAEEDA),
    icon: Icons.monetization_on_outlined,
    stats: [
      StatItem(label: 'Investissement', value: '50K€', change: 'Budget alloué', isUp: false),
      StatItem(label: 'ROI estimé', value: '2.4x', change: '+0.3 vs prévu', isUp: true),
    ],
  ),
};
