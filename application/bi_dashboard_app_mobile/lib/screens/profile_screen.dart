import 'package:flutter/material.dart';
import '../models/role_config.dart';
import 'login_screen.dart';

class ProfileScreen extends StatelessWidget {
  final UserRole role;
  const ProfileScreen({super.key, required this.role});

  @override
  Widget build(BuildContext context) {
    final cfg = roleConfigs[role]!;
    return Scaffold(
      backgroundColor: const Color(0xFFF5F5F5),
      appBar: AppBar(
        backgroundColor: Colors.white,
        elevation: 0,
        surfaceTintColor: Colors.transparent,
        title: const Text('Mon profil',
            style: TextStyle(fontSize: 17, fontWeight: FontWeight.w600, color: Color(0xFF2C2C2A))),
        actions: [
          Container(
            margin: const EdgeInsets.only(right: 16),
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
            decoration: BoxDecoration(color: cfg.lightColor, borderRadius: BorderRadius.circular(20)),
            child: Text(cfg.label,
                style: TextStyle(fontSize: 12, fontWeight: FontWeight.w600, color: cfg.primaryColor)),
          ),
        ],
      ),
      body: SingleChildScrollView(
        child: Column(
          children: [
            // Avatar header
            Container(
              width: double.infinity, color: Colors.white,
              padding: const EdgeInsets.symmetric(vertical: 28),
              child: Column(children: [
                Container(
                  width: 72, height: 72,
                  decoration: BoxDecoration(color: cfg.lightColor, shape: BoxShape.circle),
                  child: Center(
                    child: Text(cfg.label[0],
                        style: TextStyle(fontSize: 28, fontWeight: FontWeight.w700,
                            color: cfg.primaryColor)),
                  ),
                ),
                const SizedBox(height: 12),
                Text('Utilisateur ${cfg.label}',
                    style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w700,
                        color: Color(0xFF2C2C2A))),
                const SizedBox(height: 4),
                Text('Rôle : ${cfg.label}',
                    style: const TextStyle(fontSize: 14, color: Color(0xFF888780))),
              ]),
            ),
            const SizedBox(height: 12),
            _section('Mon compte', [
              _item(Icons.person_outlined, 'Informations personnelles'),
              _item(Icons.notifications_outlined, 'Notifications'),
              _item(Icons.lock_outlined, 'Sécurité'),
            ]),
            const SizedBox(height: 12),
            _section('Application', [
              _item(Icons.bar_chart_rounded, 'Mes tableaux de bord'),
              _item(Icons.info_outlined, 'À propos'),
            ]),
            const SizedBox(height: 24),
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16),
              child: SizedBox(
                width: double.infinity,
                child: ElevatedButton.icon(
                  onPressed: () => Navigator.of(context).pushAndRemoveUntil(
                    MaterialPageRoute(builder: (_) => const LoginScreen()), (_) => false),
                  icon: const Icon(Icons.logout_rounded, size: 18),
                  label: const Text('Se déconnecter', style: TextStyle(fontWeight: FontWeight.w600)),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: const Color(0xFFFCEBEB),
                    foregroundColor: const Color(0xFFA32D2D),
                    elevation: 0,
                    padding: const EdgeInsets.symmetric(vertical: 14),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                ),
              ),
            ),
            const SizedBox(height: 32),
          ],
        ),
      ),
    );
  }

  Widget _section(String title, List<Widget> items) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.only(left: 4, bottom: 8),
            child: Text(title.toUpperCase(),
                style: const TextStyle(fontSize: 11, color: Color(0xFF888780),
                    letterSpacing: 0.5, fontWeight: FontWeight.w600)),
          ),
          Container(
            decoration: BoxDecoration(
              color: Colors.white,
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: const Color(0xFFD3D1C7), width: 0.5),
            ),
            child: Column(
              children: items.asMap().entries.map((e) => Column(children: [
                e.value,
                if (e.key < items.length - 1)
                  const Divider(height: 1, indent: 52, color: Color(0xFFD3D1C7), thickness: 0.5),
              ])).toList(),
            ),
          ),
        ],
      ),
    );
  }

  Widget _item(IconData icon, String label) {
    return ListTile(
      leading: Icon(icon, size: 20, color: const Color(0xFF888780)),
      title: Text(label, style: const TextStyle(fontSize: 14, color: Color(0xFF2C2C2A))),
      trailing: const Icon(Icons.chevron_right_rounded, size: 18, color: Color(0xFFB4B2A9)),
      contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 2),
      onTap: () {},
    );
  }
}
