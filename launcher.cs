using System;
using System.Diagnostics;
using System.Text;
class Launcher {
  static string Quote(string a) {
    if (a.Length == 0) return "\"\"";
    StringBuilder sb = new StringBuilder();
    sb.Append('"');
    int bs = 0;
    foreach (char c in a) {
      if (c == '\\') { bs++; sb.Append(c); }
      else if (c == '"') { sb.Append('\\', bs * 2 + 1); sb.Append('"'); bs = 0; }
      else { bs = 0; sb.Append(c); }
    }
    sb.Append('\\', bs * 2);
    sb.Append('"');
    return sb.ToString();
  }
  static int Main(string[] args) {
    var psi = new ProcessStartInfo(@"C:\Users\ASUS\.local\node\node.exe");
    StringBuilder s = new StringBuilder();
    s.Append("--import ");
    s.Append(Quote("file:///E:/deepseek-harness/node_modules/tsx/dist/esm/index.mjs"));
    s.Append(" ");
    s.Append(Quote(@"E:\deepseek-harness\apps\cli\src\bin.ts"));
    foreach (var a in args) { s.Append(" "); s.Append(Quote(a)); }
    psi.Arguments = s.ToString();
    psi.UseShellExecute = false;
    var p = Process.Start(psi);
    p.WaitForExit();
    return p.ExitCode;
  }
}
