import 'package:flutter/material.dart';
import 'package:webview_flutter/webview_flutter.dart';
import '../models/role_config.dart';

class PowerBIScreen extends StatefulWidget {
  final RoleConfig config;
  const PowerBIScreen({super.key, required this.config});
  @override
  State<PowerBIScreen> createState() => _PowerBIScreenState();
}

class _PowerBIScreenState extends State<PowerBIScreen> {
  late final WebViewController _ctrl;
  bool _loading = true;
  bool _error = false;

  @override
  void initState() {
    super.initState();
    _ctrl = WebViewController()
      ..setJavaScriptMode(JavaScriptMode.unrestricted)
      ..setNavigationDelegate(NavigationDelegate(
        onPageStarted: (_) => setState(() { _loading = true; _error = false; }),
        onPageFinished: (_) => setState(() => _loading = false),
        onWebResourceError: (_) => setState(() { _error = true; _loading = false; }),
      ))
      ..loadRequest(Uri.parse(widget.config.powerBiUrl));
  }

  @override
  Widget build(BuildContext context) {
    final cfg = widget.config;
    return Scaffold(
      appBar: AppBar(
        backgroundColor: Colors.white,
        elevation: 0,
        surfaceTintColor: Colors.transparent,
        leading: IconButton(
          icon: const Icon(Icons.arrow_back_ios_new_rounded, size: 20),
          onPressed: () => Navigator.of(context).pop(),
        ),
        title: Text(cfg.dashboardTitle,
            style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w600, color: Color(0xFF2C2C2A))),
        actions: [
          Container(
            margin: const EdgeInsets.only(right: 12),
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
            decoration: BoxDecoration(color: cfg.lightColor, borderRadius: BorderRadius.circular(20)),
            child: Text('Power BI',
                style: TextStyle(fontSize: 11, fontWeight: FontWeight.w600, color: cfg.primaryColor)),
          ),
        ],
      ),
      body: Stack(
        children: [
          if (!_error) WebViewWidget(controller: _ctrl),
          if (_error)
            Center(
              child: Padding(
                padding: const EdgeInsets.all(32),
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    Icon(Icons.wifi_off_rounded, size: 60, color: cfg.primaryColor.withOpacity(0.4)),
                    const SizedBox(height: 16),
                    const Text('Impossible de charger le dashboard',
                        style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
                        textAlign: TextAlign.center),
                    const SizedBox(height: 8),
                    const Text(
                        'Vérifiez votre URL Power BI dans lib/models/role_config.dart',
                        style: TextStyle(fontSize: 13, color: Color(0xFF888780)),
                        textAlign: TextAlign.center),
                    const SizedBox(height: 24),
                    ElevatedButton.icon(
                      onPressed: () {
                        setState(() { _loading = true; _error = false; });
                        _ctrl.reload();
                      },
                      icon: const Icon(Icons.refresh_rounded, size: 18),
                      label: const Text('Réessayer'),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: cfg.primaryColor, foregroundColor: Colors.white,
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                        elevation: 0,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          if (_loading)
            LinearProgressIndicator(
              backgroundColor: cfg.lightColor,
              valueColor: AlwaysStoppedAnimation<Color>(cfg.primaryColor),
            ),
        ],
      ),
    );
  }
}
