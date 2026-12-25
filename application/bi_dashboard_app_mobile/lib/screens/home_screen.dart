import 'package:flutter/material.dart';
import '../models/role_config.dart';
import 'dashboard_screen.dart';
import 'profile_screen.dart';

class HomeScreen extends StatefulWidget {
  final UserRole role;
  const HomeScreen({super.key, required this.role});
  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  int _index = 0;
  late final RoleConfig _cfg;

  @override
  void initState() {
    super.initState();
    _cfg = roleConfigs[widget.role]!;
  }

  @override
  Widget build(BuildContext context) {
    final screens = [
      DashboardScreen(role: widget.role),
      ProfileScreen(role: widget.role),
    ];
    return Scaffold(
      body: IndexedStack(index: _index, children: screens),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _index,
        onDestinationSelected: (i) => setState(() => _index = i),
        backgroundColor: Colors.white,
        indicatorColor: _cfg.lightColor,
        destinations: [
          NavigationDestination(
            icon: const Icon(Icons.dashboard_outlined),
            selectedIcon: Icon(Icons.dashboard, color: _cfg.primaryColor),
            label: 'Dashboard',
          ),
          NavigationDestination(
            icon: const Icon(Icons.person_outline),
            selectedIcon: Icon(Icons.person, color: _cfg.primaryColor),
            label: 'Profil',
          ),
        ],
      ),
    );
  }
}
