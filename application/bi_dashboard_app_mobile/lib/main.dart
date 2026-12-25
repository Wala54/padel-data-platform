import 'package:flutter/material.dart';
import 'screens/login_screen.dart';

void main() {
  runApp(const BIDashboardApp());
}

class BIDashboardApp extends StatelessWidget {
  const BIDashboardApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'BI Dashboard',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        fontFamily: 'Roboto',
        scaffoldBackgroundColor: const Color(0xFFF5F5F5),
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF185FA5),
        ),
      ),
      home: const LoginScreen(),
    );
  }
}
