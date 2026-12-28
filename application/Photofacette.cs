// Photofacette.exe : ouvre Photofacette dans sa propre fenetre, et arrete tout quand on la ferme.
// Reconstruire apres un changement : application\construire.bat   (compilateur fourni avec Windows, rien a installer : C# 5)
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Photofacette")]
[assembly: AssemblyProduct("Photofacette")]
[assembly: AssemblyVersion("1.0.2.0")]

static class Programme
{
    internal static readonly string Racine = AppDomain.CurrentDomain.BaseDirectory;
    internal static readonly string Donnees = Path.Combine(Racine, "donnees");
    internal static readonly string Journal = Path.Combine(Donnees, "journal.txt");

    static readonly bool Fr = EnFrancais();

    /// Comme langue.py : PHOTOFACETTE_LANGUE, puis langue.txt, sinon la langue de Windows.
    static bool EnFrancais()
    {
        string fichier = Path.Combine(Racine, "langue.txt");
        foreach (string v in new string[] { Environment.GetEnvironmentVariable("PHOTOFACETTE_LANGUE"), File.Exists(fichier) ? File.ReadAllText(fichier) : null })
        {
            string l = (v ?? "").Trim().ToLowerInvariant();
            if (l.StartsWith("fr")) return true;
            if (l.StartsWith("en")) return false;
        }
        return System.Globalization.CultureInfo.CurrentUICulture.TwoLetterISOLanguageName == "fr";
    }

    internal static string T(string francais, string anglais) { return Fr ? francais : anglais; }

    [STAThread]
    static void Main(string[] args)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        bool premiere;
        using (new Mutex(true, "Photofacette-application", out premiere))
        {
            if (!premiere) { Fenetres.MontreCelleOuverte(); return; }
            Directory.CreateDirectory(Donnees);
            Travaux.Regroupe();
            // un autre script peut etre donne pour essayer la fenetre sans charger les modeles
            Application.Run(new Accueil(args.Length > 0 ? args[0] : Path.Combine(Racine, "app.py")));
        }
    }
}

/// Petite fenetre affichee pendant le demarrage. Elle surveille ensuite la grande fenetre, puis arrete le moteur.
class Accueil : Form
{
    static readonly Color Encre = Color.FromArgb(16, 27, 51), Mimosa = Color.FromArgb(255, 199, 46), Gris = Color.FromArgb(168, 178, 204);
    readonly string script;
    readonly Image logo;
    readonly System.Windows.Forms.Timer battement = new System.Windows.Forms.Timer();
    readonly Stopwatch depuis = Stopwatch.StartNew();
    readonly Queue<string> dernieres = new Queue<string>();
    StreamWriter journal;
    Process moteur;
    volatile bool fini;
    string etat = Programme.T("Ouverture...", "Opening...");

    public Accueil(string script)
    {
        this.script = script;
        Text = "Photofacette";
        AutoScaleMode = AutoScaleMode.Dpi;
        FormBorderStyle = FormBorderStyle.None;
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(440, 300);
        BackColor = Encre;
        DoubleBuffered = true;
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        logo = Image.FromStream(Assembly.GetExecutingAssembly().GetManifestResourceStream("logo.png"));
        Button annuler = new Button();
        annuler.Text = Programme.T("Annuler", "Cancel");
        annuler.FlatStyle = FlatStyle.Flat;
        annuler.FlatAppearance.BorderSize = 0;
        annuler.ForeColor = Gris;
        annuler.Font = new Font("Segoe UI", 9f);
        annuler.SetBounds(170, 258, 100, 30);
        annuler.Click += delegate { Quitte(); };
        CancelButton = annuler;
        Controls.Add(annuler);
        battement.Interval = 30;
        battement.Tick += delegate { Invalidate(new Rectangle(0, ClientSize.Height / 2, ClientSize.Width, ClientSize.Height / 3)); };
        battement.Start();
        Shown += delegate { Thread t = new Thread(Travaille); t.IsBackground = true; t.Start(); };
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        Graphics g = e.Graphics;
        float k = ClientSize.Width / 440f;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.InterpolationMode = InterpolationMode.HighQualityBicubic;
        g.DrawImage(logo, 172 * k, 24 * k, 96 * k, 96 * k);
        using (Font nom = new Font("Segoe UI Semibold", 20f))
        using (Font petit = new Font("Segoe UI", 10f))
        {
            TextRenderer.DrawText(g, "Photofacette", nom, new Rectangle(0, (int)(126 * k), ClientSize.Width, (int)(44 * k)), Color.White, TextFormatFlags.HorizontalCenter);
            TextRenderer.DrawText(g, etat, petit, new Rectangle((int)(20 * k), (int)(178 * k), ClientSize.Width - (int)(40 * k), (int)(26 * k)), Gris, TextFormatFlags.HorizontalCenter);
        }
        RectangleF piste = new RectangleF(110 * k, 222 * k, 220 * k, 4 * k);
        using (SolidBrush b = new SolidBrush(Color.FromArgb(38, 54, 92))) g.FillRectangle(b, piste);
        double p = (1 - Math.Cos(depuis.Elapsed.TotalSeconds * 2)) / 2;  // va-et-vient : la duree exacte n'est pas connue
        using (SolidBrush b = new SolidBrush(Mimosa)) g.FillRectangle(b, piste.X + (float)p * piste.Width * .7f, piste.Y, piste.Width * .3f, piste.Height);
    }

    void Dit(string texte) { etat = texte; if (!fini) try { BeginInvoke((MethodInvoker)Invalidate); } catch (InvalidOperationException) { } }

    void Quitte()
    {
        fini = true;
        try { if (moteur != null && !moteur.HasExited) moteur.Kill(); } catch (Exception) { }
        Environment.Exit(0);  // le groupe de travaux se ferme avec nous : tout ce que le moteur a lance s'arrete aussi
    }

    void Travaille()
    {
        try
        {
            int port = 7860;
            string adresse = "http://127.0.0.1:" + port + "/";
            bool deja = Reseau.EstPhotofacette(adresse);  // deja lance par Lancer.bat : on ouvre seulement une fenetre dessus
            if (!deja)
            {
                port = Reseau.PortLibre(port);
                adresse = "http://127.0.0.1:" + port + "/";
                Demarre(port);
                while (!Reseau.EstPhotofacette(adresse))
                {
                    if (fini) return;
                    if (moteur.HasExited) { Echec(Programme.T("Photofacette n'a pas pu s'ouvrir.", "Photofacette could not open.")); return; }
                    if (depuis.Elapsed.TotalMinutes > 10) { Echec(Programme.T("Photofacette met trop de temps \u00e0 s'ouvrir.", "Photofacette is taking too long to open.")); return; }
                    if (depuis.Elapsed.TotalSeconds > 45) Dit(Programme.T("Toujours en cours, le disque travaille...", "Still working, the disk is busy..."));
                    else if (depuis.Elapsed.TotalSeconds > 3) Dit(Programme.T("Pr\u00e9paration, environ une minute...", "Getting ready, about a minute..."));
                    Thread.Sleep(400);
                }
            }
            Process grande = Fenetres.Ouvre(adresse);
            if (grande == null)  // ni Chrome ni Edge : navigateur habituel, et cette petite fenetre sert a tout arreter
            {
                Process.Start("explorer.exe", "\"" + adresse + "\"");
                Dit(Programme.T("Ouvert dans ton navigateur. Annuler = tout arr\u00eater.", "Open in your browser. Cancel = stop everything."));
                if (moteur != null) moteur.WaitForExit(); else Thread.Sleep(3000);
                Quitte();
            }
            Thread.Sleep(1500);
            Invoke((MethodInvoker)delegate { battement.Stop(); Hide(); });
            while (!grande.WaitForExit(1000))
                if (!deja && moteur.HasExited) { Echec(Programme.T("Photofacette s'est arr\u00eat\u00e9e toute seule.", "Photofacette stopped by itself.")); return; }
            if (!deja && Reseau.Occupe(adresse))
            {
                DialogResult r = DialogResult.No;
                Invoke((MethodInvoker)delegate
                {
                    r = MessageBox.Show(Programme.T("Une cr\u00e9ation est en cours. La laisser finir ?\n\nOui : elle continue sans fen\u00eatre, et le mod\u00e8le sera dans le dossier \u00ab sorties \u00bb.\nNon : tout s'arr\u00eate maintenant.",
                                                    "A model is being made. Let it finish?\n\nYes: it goes on without a window, and the model will be in the \"sorties\" folder.\nNo: everything stops now."),
                        "Photofacette", MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button1, MessageBoxOptions.DefaultDesktopOnly);
                });
                if (r == DialogResult.Yes) do Thread.Sleep(5000); while (!moteur.HasExited && Reseau.Occupe(adresse));
            }
            Quitte();
        }
        catch (Exception e) { if (!fini) Echec(Programme.T("Photofacette n'a pas pu s'ouvrir.", "Photofacette could not open.") + "\n\n" + e.Message); }
    }

    void Demarre(int port)
    {
        journal = new StreamWriter(Programme.Journal, false, new UTF8Encoding(false));
        journal.AutoFlush = true;
        ProcessStartInfo i = new ProcessStartInfo(Path.Combine(Programme.Racine, @"venv\Scripts\python.exe"), "-u \"" + script + "\"");
        i.WorkingDirectory = Programme.Racine;
        i.UseShellExecute = false;
        i.CreateNoWindow = true;
        i.RedirectStandardOutput = i.RedirectStandardError = true;
        i.StandardOutputEncoding = i.StandardErrorEncoding = Encoding.UTF8;
        i.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        i.EnvironmentVariables["GRADIO_SERVER_PORT"] = port.ToString();
        i.EnvironmentVariables["PHOTOFACETTE_FENETRE"] = "1";  // app.py n'ouvre pas le navigateur en plus
        moteur = new Process();
        moteur.StartInfo = i;
        moteur.OutputDataReceived += Note;
        moteur.ErrorDataReceived += Note;
        moteur.Start();
        moteur.BeginOutputReadLine();
        moteur.BeginErrorReadLine();
    }

    void Note(object s, DataReceivedEventArgs e)
    {
        if (e.Data == null) return;
        lock (dernieres)
        {
            journal.WriteLine(e.Data);
            if (e.Data.Trim().Length > 0) dernieres.Enqueue(e.Data);
            while (dernieres.Count > 6) dernieres.Dequeue();
        }
    }

    void Echec(string message)
    {
        if (fini) return;
        Thread.Sleep(500);  // laisse arriver les dernieres lignes du moteur
        lock (dernieres) if (dernieres.Count > 0) message += Programme.T("\n\nDerniers messages :\n", "\n\nLast messages:\n") + string.Join("\n", dernieres.ToArray());
        message += Programme.T("\n\nTout est \u00e9crit dans :\n", "\n\nEverything is written in:\n") + Programme.Journal;
        Invoke((MethodInvoker)delegate { MessageBox.Show(message, "Photofacette", MessageBoxButtons.OK, MessageBoxIcon.Warning, MessageBoxDefaultButton.Button1, MessageBoxOptions.DefaultDesktopOnly); });
        Quitte();
    }
}

static class Reseau
{
    static string Demande(string adresse, string corps)
    {
        HttpWebRequest r = (HttpWebRequest)WebRequest.Create(adresse);
        r.Proxy = null;
        r.Timeout = r.ReadWriteTimeout = 5000;
        if (corps != null)
        {
            r.Method = "POST";
            r.ContentType = "application/json";
            byte[] b = Encoding.UTF8.GetBytes(corps);
            using (Stream s = r.GetRequestStream()) s.Write(b, 0, b.Length);
        }
        using (WebResponse w = r.GetResponse())
        using (StreamReader l = new StreamReader(w.GetResponseStream(), Encoding.UTF8)) return l.ReadToEnd();
    }

    public static bool EstPhotofacette(string adresse)
    {
        try { return Demande(adresse, null).Contains("content=\"Photofacette\""); }
        catch (Exception) { return false; }
    }

    /// Une creation tourne-t-elle ? En cas de doute, non : la fermeture ne doit jamais rester bloquee.
    public static bool Occupe(string adresse)
    {
        try { return Demande(adresse + "gradio_api/run/occupe", "{\"data\":[]}").Contains("[true]"); }
        catch (Exception) { return false; }
    }

    public static int PortLibre(int souhaite)
    {
        foreach (int p in new int[] { souhaite, 0 })
        {
            TcpListener t = new TcpListener(IPAddress.Loopback, p);
            t.ExclusiveAddressUse = true;
            try { t.Start(); return ((IPEndPoint)t.LocalEndpoint).Port; }
            catch (SocketException) { }
            finally { t.Stop(); }
        }
        return souhaite;
    }
}

static class Fenetres
{
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern IntPtr FindWindow(string classe, string titre);
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr f);
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr f, int mode);
    [DllImport("user32.dll")] static extern bool IsIconic(IntPtr f);

    public static void MontreCelleOuverte()
    {
        IntPtr f = FindWindow("Chrome_WidgetWin_1", "Photofacette");
        if (f == IntPtr.Zero) f = FindWindow(null, "Photofacette");
        if (f == IntPtr.Zero) return;
        if (IsIconic(f)) ShowWindow(f, 9);
        SetForegroundWindow(f);
    }

    static string Cherche(string exe)
    {
        foreach (RegistryKey k in new RegistryKey[] { Registry.CurrentUser, Registry.LocalMachine })
            using (RegistryKey c = k.OpenSubKey(@"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\" + exe))
            {
                string v = c == null ? null : c.GetValue(null) as string;
                if (v != null && File.Exists(v.Trim('"'))) return v.Trim('"');
            }
        return null;
    }

    /// Fenetre sans barre d'adresse, avec un profil a part : ni les onglets ni les comptes de l'utilisateur ne sont touches.
    public static Process Ouvre(string adresse)
    {
        string nav = Cherche("chrome.exe") ?? Cherche("msedge.exe");
        if (nav == null) return null;
        string profil = Path.Combine(Programme.Donnees, "fenetre");
        // le navigateur garde l'icone de la fois d'avant, meme quand le logo a change : il la relira
        foreach (string f in new string[] { "Favicons", "Favicons-journal" })
            try { File.Delete(Path.Combine(profil, "Default", f)); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        string options = "--app=" + adresse + " --user-data-dir=\"" + profil + "\" --no-first-run --no-default-browser-check --disable-sync --disable-background-mode";
        if (!Directory.Exists(profil)) options += " --window-size=1360,960";  // ensuite, la taille choisie est gardee
        ProcessStartInfo i = new ProcessStartInfo(nav, options);
        i.UseShellExecute = false;
        return Process.Start(i);
    }
}

/// Met ce programme et tout ce qu'il lance dans un meme groupe Windows, arrete d'un bloc a la fermeture, meme en cas de plantage.
static class Travaux
{
    [StructLayout(LayoutKind.Sequential)]
    struct Base { public long a, b; public uint Drapeaux; public UIntPtr c, d; public uint e; public UIntPtr f; public uint g, h; }
    [StructLayout(LayoutKind.Sequential)]
    struct Limites { public Base Base; public ulong a, b, c, d, e, f; public UIntPtr g, h, i, j; }
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr s, string nom);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr j, int type, ref Limites l, int taille);
    [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr j, IntPtr p);
    [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();

    public static void Regroupe()
    {
        IntPtr j = CreateJobObject(IntPtr.Zero, null);
        Limites l = new Limites();
        l.Base.Drapeaux = 0x2000;  // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        SetInformationJobObject(j, 9, ref l, Marshal.SizeOf(typeof(Limites)));
        AssignProcessToJobObject(j, GetCurrentProcess());
    }
}
