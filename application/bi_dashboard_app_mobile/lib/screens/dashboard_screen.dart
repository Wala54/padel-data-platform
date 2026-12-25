import 'package:flutter/material.dart';
import '../models/role_config.dart';
import 'powerbi_screen.dart';

class DashboardScreen extends StatelessWidget {
  final UserRole role;
  const DashboardScreen({super.key, required this.role});

  @override
  Widget build(BuildContext context) {
    final cfg = roleConfigs[role]!;
    return Scaffold(
      backgroundColor: const Color(0xFFF5F5F5),
      appBar: AppBar(
        backgroundColor: Colors.white,
        elevation: 0,
        surfaceTintColor: Colors.transparent,
        title: const Text('Tableau de bord',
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
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            // Greeting
            Text('Bonjour, ${cfg.label} 👋',
                style: const TextStyle(fontSize: 14, color: Color(0xFF888780))),
            const SizedBox(height: 4),
            Text(cfg.subtitle,
                style: const TextStyle(fontSize: 20, fontWeight: FontWeight.w700, color: Color(0xFF2C2C2A))),
            const SizedBox(height: 20),
            // Stats
            Row(
              children: cfg.stats.asMap().entries.map((e) {
                final s = e.value;
                final isFirst = e.key == 0;
                return Expanded(
                  child: Container(
                    margin: EdgeInsets.only(right: isFirst ? 8 : 0),
                    padding: const EdgeInsets.all(16),
                    decoration: BoxDecoration(
                      color: Colors.white,
                      borderRadius: BorderRadius.circular(12),
                      border: Border.all(color: const Color(0xFFD3D1C7), width: 0.5),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(s.label, style: const TextStyle(fontSize: 12, color: Color(0xFF888780))),
                        const SizedBox(height: 8),
                        Text(s.value,
                            style: const TextStyle(fontSize: 22, fontWeight: FontWeight.w700,
                                color: Color(0xFF2C2C2A))),
                        const SizedBox(height: 4),
                        Row(children: [
                          Icon(
                            s.isUp ? Icons.arrow_upward_rounded : Icons.arrow_downward_rounded,
                            size: 12,
                            color: s.isUp ? const Color(0xFF3B6D11) : const Color(0xFFA32D2D),
                          ),
                          const SizedBox(width: 3),
                          Text(s.change,
                              style: TextStyle(
                                  fontSize: 11,
                                  color: s.isUp ? const Color(0xFF3B6D11) : const Color(0xFFA32D2D))),
                        ]),
                      ],
                    ),
                  ),
                );
              }).toList(),
            ),
            const SizedBox(height: 20),
            // Power BI Card
            Container(
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: const Color(0xFFD3D1C7), width: 0.5),
              ),
              child: Column(
                children: [
                  // Header
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                    decoration: const BoxDecoration(
                        border: Border(bottom: BorderSide(color: Color(0xFFD3D1C7), width: 0.5))),
                    child: Row(children: [
                      Icon(Icons.bar_chart_rounded, color: cfg.primaryColor, size: 20),
                      const SizedBox(width: 8),
                      Text(cfg.dashboardTitle,
                          style: const TextStyle(
                              fontSize: 14, fontWeight: FontWeight.w600, color: Color(0xFF2C2C2A))),
                      const Spacer(),
                      Container(
                        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                        decoration: BoxDecoration(
                            color: const Color(0xFFE6F1FB), borderRadius: BorderRadius.circular(20)),
                        child: const Text('Power BI',
                            style: TextStyle(fontSize: 10, fontWeight: FontWeight.w600,
                                color: Color(0xFF185FA5))),
                      ),
                    ]),
                  ),
                  // Preview tap zone
                  GestureDetector(
                    onTap: () => Navigator.of(context).push(
                        MaterialPageRoute(builder: (_) => PowerBIScreen(config: cfg))),
                    child: Container(
                      height: 200,
                      decoration: BoxDecoration(
                        color: cfg.lightColor.withOpacity(0.4),
                        borderRadius: const BorderRadius.only(
                            bottomLeft: Radius.circular(16), bottomRight: Radius.circular(16)),
                      ),
                      child: Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          Container(
                            width: 60, height: 60,
                            decoration: BoxDecoration(color: cfg.lightColor, shape: BoxShape.circle),
                            child: Icon(Icons.open_in_new_rounded, color: cfg.primaryColor, size: 28),
                          ),
                          const SizedBox(height: 12),
                          Text('Appuyez pour ouvrir le dashboard',
                              style: TextStyle(fontSize: 14, fontWeight: FontWeight.w500,
                                  color: cfg.primaryColor)),
                          const SizedBox(height: 6),
                          const Text('Configurez votre URL dans role_config.dart',
                              style: TextStyle(fontSize: 11, color: Color(0xFF888780))),
                        ],
                      ),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),
            // Open button
            SizedBox(
              width: double.infinity,
              child: OutlinedButton.icon(
                onPressed: () => Navigator.of(context)
                    .push(MaterialPageRoute(builder: (_) => PowerBIScreen(config: cfg))),
                icon: Icon(Icons.open_in_new_rounded, size: 18, color: cfg.primaryColor),
                label: Text('Ouvrir dans Power BI Service',
                    style: TextStyle(color: cfg.primaryColor, fontWeight: FontWeight.w600)),
                style: OutlinedButton.styleFrom(
                  padding: const EdgeInsets.symmetric(vertical: 14),
                  side: BorderSide(color: cfg.primaryColor, width: 0.5),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
