import 'package:flutter/material.dart';
import '../models/role_config.dart';
import 'home_screen.dart';

class LoginScreen extends StatefulWidget {
  const LoginScreen({super.key});
  @override
  State<LoginScreen> createState() => _LoginScreenState();
}

class _LoginScreenState extends State<LoginScreen> {
  UserRole? _selectedRole;
  final _emailCtrl = TextEditingController();
  final _passCtrl = TextEditingController();
  bool _loading = false;
  bool _obscure = true;

  @override
  void dispose() {
    _emailCtrl.dispose();
    _passCtrl.dispose();
    super.dispose();
  }

  void _login() async {
    if (_selectedRole == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Veuillez sélectionner un rôle')),
      );
      return;
    }
    setState(() => _loading = true);
    await Future.delayed(const Duration(milliseconds: 700));
    if (!mounted) return;
    Navigator.of(context).pushReplacement(
      MaterialPageRoute(builder: (_) => HomeScreen(role: _selectedRole!)),
    );
  }

  Color get _accent => _selectedRole != null
      ? roleConfigs[_selectedRole]!.primaryColor
      : const Color(0xFF185FA5);

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.white,
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.symmetric(horizontal: 28, vertical: 40),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const SizedBox(height: 16),
              // Logo
              Container(
                width: 60, height: 60,
                decoration: BoxDecoration(color: _accent, borderRadius: BorderRadius.circular(16)),
                child: const Icon(Icons.bar_chart_rounded, color: Colors.white, size: 32),
              ),
              const SizedBox(height: 16),
              const Text('BI Dashboard',
                  style: TextStyle(fontSize: 26, fontWeight: FontWeight.w700, color: Color(0xFF2C2C2A))),
              const SizedBox(height: 4),
              const Text('Accédez à vos tableaux de bord Power BI',
                  style: TextStyle(fontSize: 14, color: Color(0xFF888780))),
              const SizedBox(height: 36),
              const Text('Connectez-vous en tant que',
                  style: TextStyle(fontSize: 13, color: Color(0xFF888780))),
              const SizedBox(height: 12),
              // Role selector
              Row(
                children: UserRole.values.map((role) {
                  final cfg = roleConfigs[role]!;
                  final selected = _selectedRole == role;
                  return Expanded(
                    child: GestureDetector(
                      onTap: () => setState(() => _selectedRole = role),
                      child: AnimatedContainer(
                        duration: const Duration(milliseconds: 180),
                        margin: EdgeInsets.only(right: role != UserRole.sponsor ? 8 : 0),
                        padding: const EdgeInsets.symmetric(vertical: 14, horizontal: 6),
                        decoration: BoxDecoration(
                          color: selected ? cfg.lightColor : Colors.white,
                          border: Border.all(
                            color: selected ? cfg.primaryColor : const Color(0xFFD3D1C7),
                            width: selected ? 1.5 : 0.5,
                          ),
                          borderRadius: BorderRadius.circular(12),
                        ),
                        child: Column(children: [
                          Icon(cfg.icon, size: 26,
                              color: selected ? cfg.primaryColor : const Color(0xFF888780)),
                          const SizedBox(height: 6),
                          Text(cfg.label,
                              style: TextStyle(
                                fontSize: 12, fontWeight: FontWeight.w600,
                                color: selected ? cfg.primaryColor : const Color(0xFF5F5E5A),
                              )),
                        ]),
                      ),
                    ),
                  );
                }).toList(),
              ),
              const SizedBox(height: 24),
              // Email
              TextField(
                controller: _emailCtrl,
                keyboardType: TextInputType.emailAddress,
                decoration: _inputDecor('Email', Icons.email_outlined),
              ),
              const SizedBox(height: 12),
              // Password
              TextField(
                controller: _passCtrl,
                obscureText: _obscure,
                decoration: _inputDecor('Mot de passe', Icons.lock_outlined).copyWith(
                  suffixIcon: IconButton(
                    icon: Icon(_obscure ? Icons.visibility_outlined : Icons.visibility_off_outlined,
                        size: 20, color: const Color(0xFF888780)),
                    onPressed: () => setState(() => _obscure = !_obscure),
                  ),
                ),
              ),
              const SizedBox(height: 28),
              SizedBox(
                width: double.infinity, height: 50,
                child: ElevatedButton(
                  onPressed: _loading ? null : _login,
                  style: ElevatedButton.styleFrom(
                    backgroundColor: _accent,
                    foregroundColor: Colors.white,
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                    elevation: 0,
                  ),
                  child: _loading
                      ? const SizedBox(width: 20, height: 20,
                          child: CircularProgressIndicator(color: Colors.white, strokeWidth: 2))
                      : const Text('Se connecter',
                          style: TextStyle(fontSize: 15, fontWeight: FontWeight.w600)),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  InputDecoration _inputDecor(String label, IconData icon) => InputDecoration(
    labelText: label,
    prefixIcon: Icon(icon, size: 20, color: const Color(0xFF888780)),
    filled: true,
    fillColor: const Color(0xFFF5F5F5),
    border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: const BorderSide(color: Color(0xFFD3D1C7), width: 0.5)),
    enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: const BorderSide(color: Color(0xFFD3D1C7), width: 0.5)),
    focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: BorderSide(color: _accent, width: 1.5)),
    labelStyle: const TextStyle(color: Color(0xFF888780), fontSize: 14),
  );
}
