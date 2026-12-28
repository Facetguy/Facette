// Photofacette-Setup.exe : installe Photofacette dans un seul dossier, sans droits d'administrateur, et sert aussi a la desinstaller.
// Reconstruire apres un changement : application\construire_installateur.bat   (compilateur fourni avec Windows : C# 5)
// Sans fenetre a remplir : Photofacette-Setup.exe /auto /licence-acceptee /dossier "D:\Photofacette" [/langue fr|en] [/fidelite] [/relief] [/sans-raccourci]
//   /sources "D:\fichiers" : prend les fichiers deja telecharges dans ce dossier, s'ils y sont
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Photofacette Setup")]
[assembly: AssemblyProduct("Photofacette")]
[assembly: AssemblyVersion("1.0.2.0")]

static class Programme
{
    internal const string Version = "1.0.2";
    internal const string Guide = "https://github.com/Facetguy/Photofacette#credits-and-licences";
    internal const string Licence = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE";
    internal static bool Fr = CultureInfo.CurrentUICulture.TwoLetterISOLanguageName == "fr";
    static string[] arguments;

    internal static string T(string francais, string anglais) { return Fr ? francais : anglais; }
    internal static bool Option(string nom) { return arguments.Contains(nom, StringComparer.OrdinalIgnoreCase); }
    internal static string Valeur(string nom)
    {
        int i = Array.FindIndex(arguments, a => a.Equals(nom, StringComparison.OrdinalIgnoreCase));
        return i >= 0 && i + 1 < arguments.Length ? arguments[i + 1] : null;
    }
    internal static Stream Ressource(string nom) { return Assembly.GetExecutingAssembly().GetManifestResourceStream(nom); }

    [STAThread]
    static int Main(string[] args)
    {
        arguments = args;
        ServicePointManager.SecurityProtocol |= SecurityProtocolType.Tls12;
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        if (Valeur("/langue") != null) Fr = Valeur("/langue").StartsWith("fr", StringComparison.OrdinalIgnoreCase);
        try
        {
            if (Option("/desinstaller")) return Desinstallation.Ouvre();
            Travaux.Regroupe();
            Fenetre f = new Fenetre();
            Application.Run(f);
            return f.Reussi || !Option("/auto") ? 0 : 1;
        }
        catch (Exception e)
        {
            MessageBox.Show(e.Message, "Photofacette", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}

/// Une erreur dont le message est fait pour l'utilisateur.
class Souci : Exception { public Souci(string message) : base(message) { } }

/// Tout ce que fait l'installation, sans rien savoir de la fenetre.
class Installation
{
    // versions essayees ensemble ; changer un numero refait l'etape concernee chez ceux qui mettent a jour
    const string PythonVersion = "3.12.10", PythonEmpreinte = "0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8";
    const string Hunyuan = "f8db63096c8282cb27354314d896feba5ba6ff8a", ComfyUI = "0.50.0";
    // --no-deps : les dependances arrivent a l'etape suivante, a leur version essayee
    const string TorchPhotofacette = "--no-deps torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128";
    const string TorchComfy = "--no-deps torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130";
    internal const int CheminMax = 90;  // Windows refuse les chemins de plus de 259 caracteres ; le plus long fichier installe en prend 161
    internal static readonly string[] Dossiers = { "python", "venv", "Hunyuan3D-2", "ComfyUI", "comfy_photofacette", "application", "donnees", "telechargements", "__pycache__" };

    public string Dossier, Sources;
    public bool Fidelite, Relief, Bureau;
    public Action<string> Titre = delegate { }, Detail = delegate { };
    public Action<double> Avance = delegate { };
    readonly Queue<string> dernieres = new Queue<string>();
    StreamWriter journal;
    double fait, total, poids;

    static string T(string fr, string en) { return Programme.T(fr, en); }
    string Dans(params string[] morceaux) { return Path.Combine(new[] { Dossier }.Concat(morceaux).ToArray()); }
    internal static string Marque(string dossier) { return Path.Combine(dossier, "donnees", "installe.txt"); }
    public string Journal { get { return Dans("donnees", "installation.txt"); } }

    /// Place a prevoir sur le disque, en Go : programmes et modeles, dont ceux du mode rapide qui arrivent au premier usage.
    public static int Place(bool fidelite, bool relief) { return 45 + (fidelite ? 20 : 0) + (relief ? 5 : 0); }
    public static int ATelecharger(bool fidelite, bool relief) { return 15 + (fidelite || relief ? 3 : 0) + (fidelite ? 15 : 0) + (relief ? 5 : 0); }

    /// Le dossier ou installer vraiment : jamais au milieu d'autres fichiers.
    public static string Choisi(string saisi)
    {
        string d;
        try { d = Path.GetFullPath(saisi.Trim().Trim('"')); }
        catch (Exception) { throw new Souci(T("Ce dossier n'est pas valable.", "This folder is not valid.")); }
        if (!Libre(d)) d = Path.Combine(d, "Photofacette");
        if (!Libre(d)) throw new Souci(T("Ce dossier contient déjà autre chose : ", "This folder already contains something else: ") + d);
        if (d.Length > CheminMax) throw new Souci(T("Le chemin de ce dossier est trop long. Choisis un dossier plus proche de la racine du disque.",
                                                    "The path of this folder is too long. Choose a folder closer to the root of the drive."));
        return d;
    }

    /// Dossier absent, vide, deja a Photofacette, ou qui n'a garde que ce que la desinstallation laisse.
    static bool Libre(string d)
    {
        return d != Path.GetPathRoot(d) && (!Directory.Exists(d) || File.Exists(Marque(d))
            || Directory.EnumerateFileSystemEntries(d).All(x => new[] { "modeles", "sorties" }.Contains(Path.GetFileName(x).ToLowerInvariant())));
    }

    /// Ce qui empechera Photofacette de bien marcher sur ce PC ; vide si tout va bien.
    public static string Avertissement()
    {
        string smi = Path.Combine(Environment.SystemDirectory, "nvidia-smi.exe"), r = "";
        if (File.Exists(smi))
        {
            ProcessStartInfo i = new ProcessStartInfo(smi, "--query-gpu=driver_version,memory.total --format=csv,noheader,nounits");
            i.UseShellExecute = false; i.CreateNoWindow = true; i.RedirectStandardOutput = true;
            using (Process p = Process.Start(i)) { r = p.StandardOutput.ReadToEnd(); p.WaitForExit(); }
        }
        Match m = Regex.Match(r, @"(\d+)\.\d+\s*,\s*(\d+)");
        if (!m.Success) return T("Aucune carte graphique NVIDIA n'a été trouvée. Sans elle, Photofacette sera beaucoup trop lente pour être utile.",
                                 "No NVIDIA graphics card was found. Without one, Photofacette will be far too slow to be useful.");
        if (int.Parse(m.Groups[1].Value) < 580) return T("Le pilote de ta carte graphique est trop ancien (version 580 ou plus récente demandée). Mets-le à jour depuis nvidia.com, puis relance l'installateur.",
                                                        "The driver of your graphics card is too old (version 580 or newer is needed). Update it from nvidia.com, then start the setup again.");
        if (int.Parse(m.Groups[2].Value) < 11000) return T("Ta carte graphique a moins de 12 Go de mémoire. Photofacette n'a jamais été essayée avec si peu : elle risque de manquer de place.",
                                                          "Your graphics card has less than 12 GB of memory. Photofacette was never tested with so little: it may run out of memory.");
        return "";
    }

    public static bool PhotofacetteOuverte()
    {
        foreach (string nom in new[] { "Photofacette-application", AncienNom.Mutex })
        {
            Mutex m;
            if (!Mutex.TryOpenExisting(nom, out m)) continue;
            m.Dispose();
            return true;
        }
        return false;
    }

    // ------------------------------------------------------------ les etapes

    class Etape { public string Cle, Titre; public double Poids; public Action Fais; }

    public void Fais()
    {
        if (PhotofacetteOuverte()) throw new Souci(T("Photofacette est ouverte. Ferme-la, puis réessaie.", "Photofacette is open. Close it, then try again."));
        Directory.CreateDirectory(Dans("donnees"));
        Directory.CreateDirectory(Dans("telechargements"));
        journal = new StreamWriter(Journal, true, new UTF8Encoding(false));
        journal.AutoFlush = true;
        Note("--- Photofacette " + Programme.Version + ", " + DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") + ", " + Environment.OSVersion);
        if (!File.Exists(Marque(Dossier))) File.WriteAllText(Marque(Dossier), "Photofacette\r\n");  // des maintenant : une installation coupee doit pouvoir reprendre
        List<Etape> etapes = new List<Etape>();
        Action<string, string, double, Action> ajoute = (cle, titre, p, a) => etapes.Add(new Etape { Cle = cle, Titre = titre, Poids = p, Fais = a });
        string py = Dans("venv", "Scripts", "python.exe"), pyComfy = Dans("ComfyUI", "venv", "Scripts", "python.exe");
        ajoute(null, T("Fichiers de Photofacette", "Files of Photofacette"), 1, Copie);
        ajoute("python " + PythonVersion, "Python " + PythonVersion, 2, PosePython);
        ajoute("venv " + PythonVersion, T("Dossier de travail de Python", "Python working folder"), 2, delegate { Lance(Dans("python", "python.exe"), "-m venv --clear \"" + Dans("venv") + "\""); });
        ajoute("torch " + TorchPhotofacette, T("PyTorch (2,8 Go)", "PyTorch (2.8 GB)"), 25, delegate { Lance(py, "-m pip install --progress-bar raw " + TorchPhotofacette); });
        string versions = Dans("application", "versions-photofacette.txt"), liste = Dans("requirements.txt");
        ajoute("paquets " + Empreinte(versions, liste), T("Outils de Photofacette", "Tools of Photofacette"), 10,
               delegate { Lance(py, "-m pip install --progress-bar raw -r \"" + liste + "\" -c \"" + versions + "\""); });
        ajoute("hunyuan " + Hunyuan, "Hunyuan3D-2 (Tencent)", 3, delegate { PoseArchive("https://github.com/Tencent-Hunyuan/Hunyuan3D-2/archive/" + Hunyuan + ".zip", "Hunyuan3D-2-" + Hunyuan + ".zip", "Hunyuan3D-2"); });
        ajoute("modeles base", T("Modèles de base (11 Go)", "Basic models (11 GB)"), 60, delegate { Lance(py, "telecharger.py base"); });
        if (Fidelite || Relief)
        {
            string paquets = Dans("application", "versions-comfyui.txt");
            ajoute("comfyui " + ComfyUI, "ComfyUI " + ComfyUI, 1, delegate { PoseArchive("https://github.com/Comfy-Org/ComfyUI/archive/refs/tags/v" + ComfyUI + ".zip", "ComfyUI-" + ComfyUI + ".zip", "ComfyUI"); });
            ajoute("comfyui venv " + ComfyUI + " " + PythonVersion, T("Dossier de travail de ComfyUI", "ComfyUI working folder"), 2, delegate { Lance(Dans("python", "python.exe"), "-m venv --clear \"" + Dans("ComfyUI", "venv") + "\""); });
            ajoute("comfyui torch " + TorchComfy, T("PyTorch pour ComfyUI (2 Go)", "PyTorch for ComfyUI (2 GB)"), 20, delegate { Lance(pyComfy, "-m pip install --progress-bar raw " + TorchComfy); });
            ajoute("comfyui paquets " + Empreinte(paquets), T("Outils de ComfyUI", "Tools of ComfyUI"), 6, delegate { Lance(pyComfy, "-m pip install --progress-bar raw -r \"" + paquets + "\""); });
        }
        if (Fidelite) ajoute("modeles fidelite", T("Modèles « Fidélité maximale » (15 Go)", "\"Maximum fidelity\" models (15 GB)"), 80, delegate { Lance(py, "telecharger.py fidelite"); });
        if (Relief) ajoute("modeles relief", T("Modèles du relief (5 Go)", "Relief models (5 GB)"), 25, delegate { Lance(py, "telecharger.py relief"); });
        ajoute(null, T("Vérification", "Final check"), 2, Verifie);
        total = etapes.Sum(e => e.Poids);
        for (int n = 0; n < etapes.Count; n++)
        {
            Etape e = etapes[n];
            poids = e.Poids;
            Titre((n + 1) + " / " + etapes.Count + "   " + e.Titre);
            Detail("");
            Part(0);
            if (e.Cle == null || !File.ReadAllLines(Marque(Dossier)).Contains(e.Cle))
            {
                Note("== " + e.Titre);
                e.Fais();
                if (e.Cle != null) File.AppendAllText(Marque(Dossier), e.Cle + "\r\n");
            }
            fait += e.Poids;
            Part(0);
        }
        Raccourcis.Pose(Dossier, Bureau || Raccourcis.SurLeBureau(Dossier, AncienNom.Exe));
        Inscrit();
        AncienNom.Retire(Dossier);
        Directory.Delete(Dans("telechargements"), true);
        Note("OK");
    }

    void Copie()
    {
        using (ZipArchive z = new ZipArchive(Programme.Ressource("photofacette.zip")))
            foreach (ZipArchiveEntry e in z.Entries) Pose(e, Dossier, e.FullName);
        File.WriteAllText(Dans("langue.txt"), Programme.Fr ? "fr\r\n" : "en\r\n");
        File.Copy(Application.ExecutablePath, Dans("Desinstaller.exe"), true);
    }

    /// Empreinte de fichiers de l'archive interne : une liste de paquets changee refait l'etape.
    static string Empreinte(params string[] fichiers)
    {
        using (ZipArchive z = new ZipArchive(Programme.Ressource("photofacette.zip")))
        using (SHA256 sha = SHA256.Create())
        using (MemoryStream m = new MemoryStream())
        {
            foreach (string f in fichiers)
                using (Stream s = z.Entries.First(e => Path.GetFileName(e.FullName) == Path.GetFileName(f)).Open()) s.CopyTo(m);
            // l'ancien nom est remis dans les commentaires : une mise a jour ne refait pas l'etape pour un simple changement de nom
            return Hexa(sha.ComputeHash(Encoding.UTF8.GetBytes(Encoding.UTF8.GetString(m.ToArray()).Replace("Photofacette", "Facette")))).Substring(0, 12);
        }
    }

    void PosePython()
    {
        string zip = Telecharge("https://api.nuget.org/v3-flatcontainer/python/" + PythonVersion + "/python." + PythonVersion + ".nupkg", "python-" + PythonVersion + ".zip");
        using (SHA256 sha = SHA256.Create())
        using (FileStream f = File.OpenRead(zip))
            if (Hexa(sha.ComputeHash(f)) != PythonEmpreinte) { f.Close(); File.Delete(zip); throw new Souci(T("Le fichier de Python reçu est abîmé. Réessaie.", "The Python file received is damaged. Try again.")); }
        Deballe(zip, "tools/", "python");
    }

    void PoseArchive(string adresse, string nom, string dossier)
    {
        Deballe(Telecharge(adresse, nom), null, dossier);
    }

    /// Deballe un dossier d'une archive (le premier si racine est vide). Ce qui etait deja la est remplace fichier par fichier.
    void Deballe(string zip, string racine, string dossier)
    {
        using (ZipArchive z = ZipFile.OpenRead(zip))
        {
            string r = racine ?? z.Entries[0].FullName.Split('/')[0] + "/";
            List<ZipArchiveEntry> bons = z.Entries.Where(e => e.FullName.StartsWith(r, StringComparison.Ordinal) && e.FullName.Length > r.Length).ToList();
            if (bons.Count == 0) throw new Souci(T("Archive vide ou inattendue : ", "Empty or unexpected archive: ") + Path.GetFileName(zip));
            for (int i = 0; i < bons.Count; i++)
            {
                string nom = bons[i].FullName.Substring(r.Length);
                Pose(bons[i], Dans(dossier), racine == null ? nom : Uri.UnescapeDataString(nom));  // les paquets nuget ecrivent "%20" pour une espace
                if (i % 50 == 0) Part(.5 + .5 * i / bons.Count);
            }
        }
    }

    static void Pose(ZipArchiveEntry e, string dossier, string nom)
    {
        string cible = Path.GetFullPath(Path.Combine(dossier, nom.Replace('/', '\\')));
        if (!cible.StartsWith(Path.GetFullPath(dossier) + "\\", StringComparison.OrdinalIgnoreCase)) throw new Souci("Archive : " + nom);  // jamais en dehors du dossier
        if (nom.EndsWith("/")) { Directory.CreateDirectory(cible); return; }
        Directory.CreateDirectory(Path.GetDirectoryName(cible));
        e.ExtractToFile(cible, true);
    }

    string Telecharge(string adresse, string nom)
    {
        if (Sources != null && File.Exists(Path.Combine(Sources, nom))) { Note("fichier deja la : " + nom); return Path.Combine(Sources, nom); }
        string fichier = Dans("telechargements", nom), partiel = fichier + ".partiel";
        if (File.Exists(fichier)) return fichier;
        Note(adresse);
        for (int essai = 1; ; essai++)
            try
            {
                HttpWebRequest r = (HttpWebRequest)WebRequest.Create(adresse);
                r.UserAgent = "Photofacette-Setup";
                r.Timeout = r.ReadWriteTimeout = 60000;
                using (WebResponse w = r.GetResponse())
                using (Stream s = w.GetResponseStream())
                using (FileStream f = File.Create(partiel))
                {
                    byte[] b = new byte[1 << 17];
                    long recu = 0, taille = w.ContentLength;
                    for (int n; (n = s.Read(b, 0, b.Length)) > 0; )
                    {
                        f.Write(b, 0, n);
                        recu += n;
                        Detail(nom + "   " + recu / 1000000 + (taille > 0 ? " / " + taille / 1000000 : "") + T(" Mo", " MB"));
                        if (taille > 0) Part(.5 * recu / taille);
                    }
                    if (taille > 0 && recu != taille) throw new IOException(T("téléchargement incomplet", "incomplete download"));
                }
                File.Move(partiel, fichier);
                return fichier;
            }
            catch (Exception e)
            {
                if (!(e is WebException || e is IOException)) throw;
                Note("essai " + essai + " : " + e.Message);
                if (essai == 3) throw new Souci(T("Téléchargement impossible. Vérifie ta connexion internet, puis relance l'installateur : il reprendra où il en était.",
                                                  "Could not download. Check your internet connection, then start the setup again: it will go on where it stopped.") + "\n\n" + adresse + "\n" + e.Message);
                Thread.Sleep(4000);
            }
    }

    void Verifie()
    {
        Lance(Dans("venv", "Scripts", "python.exe"), "-c \"import torch, onnxruntime, gradio, rembg, pymeshlab, xatlas; print('CUDA', torch.cuda.is_available())\"");
        if (Fidelite || Relief) Lance(Dans("ComfyUI", "venv", "Scripts", "python.exe"), "-c \"import torch, transformers, comfy_aimdo, comfyui_frontend_package; print('CUDA', torch.cuda.is_available())\"");
    }

    void Inscrit()
    {
        string moi = Dans("Desinstaller.exe");
        using (RegistryKey k = Registry.CurrentUser.CreateSubKey(Desinstallation.Cle))
        {
            k.SetValue("DisplayName", "Photofacette");
            k.SetValue("DisplayVersion", Programme.Version);
            k.SetValue("Publisher", "Facetguy");
            k.SetValue("DisplayIcon", Dans("Photofacette.exe"));
            k.SetValue("InstallLocation", Dossier);
            k.SetValue("UninstallString", "\"" + moi + "\" /desinstaller");
            k.SetValue("NoModify", 1);
            k.SetValue("NoRepair", 1);
        }
    }

    // ------------------------------------------------------------ outils

    void Part(double p) { Avance((fait + poids * Math.Max(0, Math.Min(1, p))) / total); }
    void Note(string ligne) { lock (dernieres) journal.WriteLine(ligne); }
    static string Hexa(byte[] b) { return BitConverter.ToString(b).Replace("-", "").ToLowerInvariant(); }

    void Lance(string exe, string args)
    {
        Note("> " + args);
        ProcessStartInfo i = new ProcessStartInfo(exe, args);
        i.WorkingDirectory = Dossier;
        i.UseShellExecute = false;
        i.CreateNoWindow = true;
        i.RedirectStandardOutput = i.RedirectStandardError = true;
        i.StandardOutputEncoding = i.StandardErrorEncoding = Encoding.UTF8;
        // les reglages Python de l'utilisateur ne doivent pas s'en meler
        foreach (string v in i.EnvironmentVariables.Keys.Cast<string>().Where(v => v.StartsWith("PIP_", StringComparison.OrdinalIgnoreCase) || v.StartsWith("PYTHON", StringComparison.OrdinalIgnoreCase) || v.Equals("VIRTUAL_ENV", StringComparison.OrdinalIgnoreCase)).ToList())
            i.EnvironmentVariables.Remove(v);
        i.EnvironmentVariables["PIP_CONFIG_FILE"] = "nul";
        i.EnvironmentVariables["PIP_DISABLE_PIP_VERSION_CHECK"] = i.EnvironmentVariables["PIP_NO_INPUT"] = "1";
        i.EnvironmentVariables["PYTHONNOUSERSITE"] = i.EnvironmentVariables["PYTHONUTF8"] = i.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1";
        i.EnvironmentVariables["TQDM_POSITION"] = "-1";  // huggingface_hub : montre l'avancement meme sans vraie console
        string fichier = "";
        dernieres.Clear();
        using (Process p = new Process())
        {
            p.StartInfo = i;
            DataReceivedEventHandler lit = (s, e) =>
            {
                if (e.Data == null || e.Data.Trim().Length == 0) return;
                string l = e.Data.Trim();
                Match m = Regex.Match(l, @"^Progress (\d+) of (\d+)$");
                if (m.Success)  // pip
                {
                    double a = double.Parse(m.Groups[1].Value), b = double.Parse(m.Groups[2].Value);
                    Detail(fichier + "   " + (int)(a / 1e6) + " / " + (int)(b / 1e6) + T(" Mo", " MB"));
                    if (b > 2e8) Part(.8 * a / b);  // les petits fichiers feraient sauter la barre
                    return;
                }
                m = Regex.Match(l, @"(\d+)%\|[^|]*\|\s*(.*)$");
                if (m.Success)  // Hugging Face
                {
                    Detail(l.Substring(0, l.IndexOf('%')) + "%   " + m.Groups[2].Value);
                    if (m.Groups[2].Value.Contains("G/") || m.Groups[2].Value.Contains("G [")) Part(int.Parse(m.Groups[1].Value) / 100.0);
                    return;
                }
                m = Regex.Match(l, @"^(?:Downloading|Using cached) (\S+)");
                if (m.Success) fichier = m.Groups[1].Value.Split('/').Last();
                lock (dernieres)
                {
                    journal.WriteLine(l);
                    dernieres.Enqueue(l);
                    while (dernieres.Count > 8) dernieres.Dequeue();
                }
                Detail(l);
            };
            p.OutputDataReceived += lit;
            p.ErrorDataReceived += lit;
            p.Start();
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            p.WaitForExit();
            if (p.ExitCode != 0)
                lock (dernieres) throw new Souci(T("Cette étape a échoué. Relance l'installateur pour réessayer : il reprendra où il en était.",
                                                   "This step failed. Start the setup again to retry: it will go on where it stopped.") + "\n\n" + string.Join("\n", dernieres.ToArray()));
        }
    }
}

static class Raccourcis
{
    static readonly string[] Lieux = { Environment.GetFolderPath(Environment.SpecialFolder.Programs), Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory) };

    static object Lien(string chemin)
    {
        Type t = Type.GetTypeFromProgID("WScript.Shell");
        return t.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, Activator.CreateInstance(t), new object[] { chemin });
    }
    static string Lis(object lien, string nom) { return (string)lien.GetType().InvokeMember(nom, BindingFlags.GetProperty, null, lien, null); }
    static void Ecris(object lien, string nom, string valeur) { lien.GetType().InvokeMember(nom, BindingFlags.SetProperty, null, lien, new object[] { valeur }); }
    static bool EstANous(string chemin, string dossier, string exe = "Photofacette.exe")
    {
        return Lis(Lien(chemin), "TargetPath").Equals(Path.Combine(dossier, exe), StringComparison.OrdinalIgnoreCase);
    }

    public static bool SurLeBureau(string dossier, string exe)
    {
        return Directory.GetFiles(Lieux[1], Path.GetFileNameWithoutExtension(exe) + "*.lnk").Any(c => EstANous(c, dossier, exe));
    }

    /// Un raccourci du meme nom qui mene ailleurs n'est jamais remplace.
    public static void Pose(string dossier, bool bureau)
    {
        foreach (string lieu in bureau ? Lieux : Lieux.Take(1))
            for (int n = 1; n < 10; n++)
            {
                string chemin = Path.Combine(lieu, n == 1 ? "Photofacette.lnk" : "Photofacette (" + n + ").lnk");
                if (File.Exists(chemin) && !EstANous(chemin, dossier)) continue;
                object l = Lien(chemin);
                Ecris(l, "TargetPath", Path.Combine(dossier, "Photofacette.exe"));
                Ecris(l, "WorkingDirectory", dossier);
                l.GetType().InvokeMember("Save", BindingFlags.InvokeMethod, null, l, null);
                break;
            }
    }

    public static void Enleve(string dossier, string exe = "Photofacette.exe")
    {
        foreach (string lieu in Lieux)
            foreach (string chemin in Directory.GetFiles(lieu, Path.GetFileNameWithoutExtension(exe) + "*.lnk"))
                if (EstANous(chemin, dossier, exe)) File.Delete(chemin);
    }
}

/// Jusqu'a la 1.0.1, l'application s'appelait Facette. Une mise a jour enleve ce qui porte encore ce nom, dans ce dossier seulement.
static class AncienNom
{
    internal const string Exe = "Facette.exe", Mutex = "Facette-application", Cle = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\Facette";
    static readonly string[] Fichiers = { Exe, @"application\Facette.cs", @"application\facette.ico", @"application\facette.manifest", @"application\versions-facette.txt" };

    public static void Retire(string dossier)
    {
        foreach (string f in Fichiers.Select(f => Path.Combine(dossier, f)).Where(File.Exists)) File.Delete(f);
        Desinstallation.Efface(Path.Combine(dossier, "comfy_facette"));
        Raccourcis.Enleve(dossier, Exe);
        Desinstallation.Oublie(Cle, dossier);
    }
}

static class Desinstallation
{
    internal const string Cle = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\Photofacette";
    static string T(string fr, string en) { return Programme.T(fr, en); }

    public static int Ouvre()
    {
        string dossier = Programme.Valeur("/dossier");
        if (dossier == null)  // lance depuis le dossier de Photofacette : une copie temporaire prend le relais, pour pouvoir tout effacer
        {
            string copie = Path.Combine(Path.GetTempPath(), "Photofacette-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(copie);
            string exe = Path.Combine(copie, "Desinstaller.exe");
            File.Copy(Application.ExecutablePath, exe);
            Process.Start(exe, "/desinstaller /dossier \"" + AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\') + "\"" + (Programme.Option("/auto") ? " /auto" : "") + (Programme.Option("/garder-modeles") ? " /garder-modeles" : ""));
            return 0;
        }
        dossier = Path.GetFullPath(dossier);
        if (!File.Exists(Installation.Marque(dossier)) || !File.Exists(Path.Combine(dossier, "Photofacette.exe")) || dossier == Path.GetPathRoot(dossier))
            throw new Souci(T("Aucune installation de Photofacette dans ce dossier : ", "No installation of Photofacette in this folder: ") + dossier);
        try { Programme.Fr = File.ReadAllText(Path.Combine(dossier, "langue.txt")).StartsWith("fr"); } catch (IOException) { }
        bool auto = Programme.Option("/auto"), garde = Programme.Option("/garder-modeles");
        while (Installation.PhotofacetteOuverte())
            if (auto || MessageBox.Show(T("Photofacette est ouverte. Ferme-la, puis clique sur OK.", "Photofacette is open. Close it, then click OK."), "Photofacette", MessageBoxButtons.OKCancel, MessageBoxIcon.Warning) != DialogResult.OK) return 1;
        if (!auto)
        {
            if (MessageBox.Show(T("Désinstaller Photofacette ?\n\nTes modèles 3D restent dans le dossier « sorties ».", "Uninstall Photofacette?\n\nYour 3D models stay in the \"sorties\" folder.") + "\n\n" + dossier,
                                "Photofacette", MessageBoxButtons.OKCancel, MessageBoxIcon.Question, MessageBoxDefaultButton.Button2) != DialogResult.OK) return 1;
            if (Directory.Exists(Path.Combine(dossier, "modeles")))
                garde = MessageBox.Show(T("Effacer aussi les modèles d'IA téléchargés ? Ils prennent beaucoup de place.\n\nNon : ils serviront si tu réinstalles Photofacette dans le même dossier.",
                                          "Also delete the downloaded AI models? They take a lot of space.\n\nNo: they will be used again if you reinstall Photofacette in the same folder."),
                                        "Photofacette", MessageBoxButtons.YesNo, MessageBoxIcon.Question) == DialogResult.No;
        }
        AncienNom.Retire(dossier);  // une mise a jour coupee a pu en laisser
        // la marque est effacee en dernier : une desinstallation coupee peut etre relancee
        string marque = Installation.Marque(dossier);
        foreach (string d in Installation.Dossiers.Where(d => d != "donnees").Concat(garde ? new string[0] : new[] { "modeles" }))
            Efface(Path.Combine(dossier, d));
        using (ZipArchive z = new ZipArchive(Programme.Ressource("photofacette.zip")))
            foreach (ZipArchiveEntry e in z.Entries)  // les fichiers poses par l'installateur, un par un ; rien d'autre
                if (!e.FullName.Contains("/")) File.Delete(Path.Combine(dossier, e.FullName));
        foreach (string f in new[] { "langue.txt", "Desinstaller.exe" }) File.Delete(Path.Combine(dossier, f));
        Raccourcis.Enleve(dossier);
        Oublie(Cle, dossier);
        Efface(Path.Combine(dossier, "donnees"));
        string sorties = Path.Combine(dossier, "sorties");
        if (Directory.Exists(sorties) && !Directory.EnumerateFileSystemEntries(sorties).Any()) Directory.Delete(sorties);
        if (!Directory.EnumerateFileSystemEntries(dossier).Any()) Directory.Delete(dossier);
        if (!auto) MessageBox.Show(T("Photofacette est désinstallée.", "Photofacette has been uninstalled."), "Photofacette", MessageBoxButtons.OK, MessageBoxIcon.Information);
        return 0;
    }

    /// Retire l'application de la liste de Windows, si c'est bien celle de ce dossier.
    internal static void Oublie(string cle, string dossier)
    {
        using (RegistryKey k = Registry.CurrentUser.OpenSubKey(cle))
            if (k != null && dossier.Equals(k.GetValue("InstallLocation") as string, StringComparison.OrdinalIgnoreCase)) Registry.CurrentUser.DeleteSubKeyTree(cle);
    }

    internal static void Efface(string dossier)
    {
        if (!Directory.Exists(dossier)) return;
        for (int essai = 1; ; essai++)
            try { Directory.Delete(dossier, true); return; }
            catch (UnauthorizedAccessException)  // un fichier en lecture seule
            {
                if (essai == 3) throw;
                foreach (string f in Directory.EnumerateFiles(dossier, "*", SearchOption.AllDirectories)) File.SetAttributes(f, FileAttributes.Normal);
            }
            catch (IOException) { if (essai == 3) throw; Thread.Sleep(1000); }  // antivirus ou explorateur encore dessus
    }
}

class Fenetre : Form
{
    static readonly Color Encre = Color.FromArgb(16, 27, 51), Mimosa = Color.FromArgb(255, 199, 46), Gris = Color.FromArgb(168, 178, 204);
    public bool Reussi;
    readonly Panel choix = new Panel(), travail = new Panel();
    readonly ComboBox langue = new ComboBox();
    readonly Label lDossier = new Label(), lPlace = new Label(), lLicence = new Label(), lTitre = new Label(), lDetail = new Label(), lConseil = new Label();
    readonly TextBox dossier = new TextBox();
    readonly Button parcourir = new Button(), installer = new Button(), fermer = new Button();
    readonly CheckBox fidelite = new CheckBox(), relief = new CheckBox(), bureau = new CheckBox(), accord = new CheckBox();
    readonly LinkLabel lien = new LinkLabel(), autres = new LinkLabel();
    readonly Barre barre = new Barre();
    readonly Image logo = Image.FromStream(Programme.Ressource("logo.png"));
    bool enCours;
    Installation inst;

    static string T(string fr, string en) { return Programme.T(fr, en); }

    public Fenetre()
    {
        AutoScaleDimensions = new SizeF(96f, 96f);
        AutoScaleMode = AutoScaleMode.Dpi;
        SuspendLayout();
        Text = "Photofacette";
        Font = new Font("Segoe UI", 9.75f);
        BackColor = Color.White;
        ForeColor = Encre;
        FormBorderStyle = FormBorderStyle.FixedSingle;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(620, 590);
        DoubleBuffered = true;
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);

        langue.DropDownStyle = ComboBoxStyle.DropDownList;
        langue.Items.AddRange(new object[] { "English", "Français" });
        langue.SelectedIndex = Programme.Fr ? 1 : 0;
        langue.SetBounds(480, 34, 116, 28);
        langue.SelectedIndexChanged += delegate { Programme.Fr = langue.SelectedIndex == 1; Textes(); };
        Controls.Add(langue);

        choix.SetBounds(0, 96, 620, 430);
        lDossier.SetBounds(24, 18, 570, 22);
        dossier.SetBounds(24, 42, 456, 27);
        parcourir.SetBounds(488, 41, 108, 29);
        fidelite.SetBounds(24, 86, 572, 42);
        relief.SetBounds(24, 130, 572, 42);
        bureau.SetBounds(24, 176, 572, 24);
        lPlace.SetBounds(24, 208, 572, 40);
        lLicence.SetBounds(24, 262, 572, 62);
        lien.SetBounds(24, 326, 572, 22);
        autres.SetBounds(24, 348, 572, 22);
        accord.SetBounds(24, 376, 572, 44);
        fidelite.CheckAlign = relief.CheckAlign = accord.CheckAlign = ContentAlignment.TopLeft;
        fidelite.TextAlign = relief.TextAlign = accord.TextAlign = ContentAlignment.TopLeft;
        fidelite.Checked = bureau.Checked = true;
        relief.Checked = false;
        lien.LinkColor = autres.LinkColor = Color.FromArgb(125, 74, 0);
        choix.Controls.AddRange(new Control[] { lDossier, dossier, parcourir, fidelite, relief, bureau, lPlace, lLicence, lien, autres, accord });
        Controls.Add(choix);

        travail.SetBounds(0, 96, 620, 430);
        travail.Visible = false;
        lTitre.Font = new Font("Segoe UI Semibold", 12f);
        lTitre.SetBounds(24, 60, 572, 30);
        barre.SetBounds(24, 104, 572, 8);
        lDetail.SetBounds(24, 126, 572, 44);
        lDetail.ForeColor = Color.FromArgb(70, 83, 111);
        lDetail.AutoEllipsis = true;
        lConseil.SetBounds(24, 200, 572, 120);
        travail.Controls.AddRange(new Control[] { lTitre, barre, lDetail, lConseil });
        Controls.Add(travail);

        installer.SetBounds(444, 540, 152, 34);
        installer.FlatStyle = FlatStyle.Flat;
        installer.FlatAppearance.BorderSize = 0;
        installer.BackColor = Mimosa;
        installer.EnabledChanged += delegate { installer.BackColor = installer.Enabled ? Mimosa : Color.FromArgb(232, 235, 242); };
        installer.Font = new Font("Segoe UI Semibold", 9.75f);
        fermer.SetBounds(324, 540, 110, 34);
        fermer.FlatStyle = FlatStyle.Flat;
        fermer.FlatAppearance.BorderColor = Gris;
        Controls.Add(installer);
        Controls.Add(fermer);
        CancelButton = fermer;

        dossier.Text = Programme.Valeur("/dossier") ?? Propose();
        dossier.TextChanged += delegate { Place(); };
        EventHandler change = delegate { Place(); };
        fidelite.CheckedChanged += change;
        relief.CheckedChanged += change;
        accord.CheckedChanged += delegate { installer.Enabled = accord.Checked; };
        lien.LinkClicked += delegate { Process.Start(Programme.Licence); };
        autres.LinkClicked += delegate { Process.Start(Programme.Guide); };
        parcourir.Click += delegate
        {
            using (FolderBrowserDialog f = new FolderBrowserDialog())
            {
                if (f.ShowDialog(this) != DialogResult.OK) return;
                try { dossier.Text = Installation.Choisi(f.SelectedPath); } catch (Souci) { dossier.Text = f.SelectedPath; }
            }
        };
        installer.Click += delegate { if (Reussi) Ouvre(); else Commence(); };
        fermer.Click += delegate { Close(); };
        installer.Enabled = false;
        ResumeLayout(false);
        PerformLayout();
        Textes();
        Shown += delegate
        {
            if (!Programme.Option("/auto")) { Previent(); return; }
            fidelite.Checked = Programme.Option("/fidelite");
            relief.Checked = Programme.Option("/relief");
            bureau.Checked = !Programme.Option("/sans-raccourci");
            if (!Programme.Option("/licence-acceptee")) { Close(); return; }
            accord.Checked = true;
            Commence();
        };
    }

    void Previent()
    {
        string a = Installation.Avertissement();
        if (a != "") MessageBox.Show(this, a, "Photofacette", MessageBoxButtons.OK, MessageBoxIcon.Warning);
    }

    /// Dans le dossier habituel des programmes de l'utilisateur, ou sur le disque le plus libre si le premier est trop plein.
    static string Propose()
    {
        foreach (string cle in new[] { Desinstallation.Cle, AncienNom.Cle })
            using (RegistryKey k = Registry.CurrentUser.OpenSubKey(cle))
            {
                string deja = k == null ? null : k.GetValue("InstallLocation") as string;
                if (deja != null && Directory.Exists(deja)) return deja;
            }
        string habituel = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "Photofacette");
        if (habituel.Length <= Installation.CheminMax && Libre(habituel) >= Installation.Place(true, true)) return habituel;
        DriveInfo d = DriveInfo.GetDrives().Where(x => x.DriveType == DriveType.Fixed && x.IsReady).OrderByDescending(x => x.AvailableFreeSpace).First();
        return Libre(habituel) * 1e9 >= d.AvailableFreeSpace * .9 && habituel.Length <= Installation.CheminMax ? habituel : Path.Combine(d.Name, "Photofacette");
    }

    static double Libre(string chemin)
    {
        try { return new DriveInfo(Path.GetPathRoot(Path.GetFullPath(chemin))).AvailableFreeSpace / 1e9; }
        catch (Exception) { return -1; }
    }

    void Textes()
    {
        Text = T("Installation de Photofacette", "Photofacette Setup");
        lDossier.Text = T("Dossier d'installation", "Installation folder");
        parcourir.Text = T("Parcourir...", "Browse...");
        fidelite.Text = T("Mode « Fidélité maximale » (conseillé) : des modèles bien plus proches des photos.\n18 Go de plus à télécharger.",
                          "\"Maximum fidelity\" mode (recommended): models much closer to the photos.\n18 GB more to download.");
        relief.Text = T("Relief plus fin : trous, rivets et bords plus nets, à partir de deux photos.\n5 Go de plus à télécharger.",
                        "Finer relief: sharper holes, rivets and edges, from two photos up.\n5 GB more to download.");
        bureau.Text = T("Raccourci sur le bureau", "Shortcut on the desktop");
        lLicence.Text = T("Photofacette utilise Hunyuan3D-2, un outil de Tencent que cet installateur télécharge pour toi. Sa licence ne s'applique pas dans l'Union européenne, au Royaume-Uni et en Corée du Sud : si tu y es, elle ne te donne pas le droit de l'utiliser.",
                          "Photofacette uses Hunyuan3D-2, a tool by Tencent that this setup downloads for you. Its licence does not apply in the European Union, the United Kingdom and South Korea: if you are there, it gives you no right to use the tool.");
        lien.Text = T("Lire la licence de Hunyuan3D-2", "Read the licence of Hunyuan3D-2");
        autres.Text = T("Licences des autres outils téléchargés", "Licences of the other tools downloaded");
        accord.Text = T("J'accepte ces licences, et je ne suis ni dans l'Union européenne, ni au Royaume-Uni, ni en Corée du Sud.",
                        "I accept these licences, and I am not in the European Union, the United Kingdom or South Korea.");
        installer.Text = T("Installer", "Install");
        fermer.Text = T("Annuler", "Cancel");
        lConseil.Text = T("Cela peut durer longtemps, selon ta connexion. Tu peux continuer à te servir du PC.\n\nSi tu fermes cette fenêtre, relance l'installateur plus tard : il reprendra où il en était.",
                          "This can take a long time, depending on your connection. You can keep using your PC.\n\nIf you close this window, start the setup again later: it will go on where it stopped.");
        Place();
        Invalidate();
    }

    void Place()
    {
        double libre = Libre(dossier.Text);
        int faut = Installation.Place(fidelite.Checked, relief.Checked);
        lPlace.Text = T("À télécharger : environ ", "To download: about ") + Installation.ATelecharger(fidelite.Checked, relief.Checked) + T(" Go. Place à prévoir : ", " GB. Space needed: ") + faut
            + T(" Go", " GB") + (libre < 0 ? "." : T(" (libre sur ce disque : ", " (free on this drive: ") + (int)libre + T(" Go).", " GB)."));
        lPlace.ForeColor = libre >= 0 && libre < faut ? Color.FromArgb(190, 40, 30) : Encre;
    }

    void Commence()
    {
        try
        {
            string d = Installation.Choisi(dossier.Text);
            double libre = Libre(d);
            if (libre < 0) throw new Souci(T("Ce disque n'est pas accessible.", "This drive is not accessible."));
            bool reprise = File.Exists(Installation.Marque(d));
            if (!reprise && libre < Installation.Place(fidelite.Checked, relief.Checked)) throw new Souci(T("Il n'y a pas assez de place sur ce disque. Choisis-en un autre, ou décoche une option.", "There is not enough space on this drive. Choose another one, or untick an option."));
            dossier.Text = d;
        }
        catch (Souci e)
        {
            if (Programme.Option("/auto")) { Console.Error.WriteLine(e.Message); Close(); return; }
            MessageBox.Show(this, e.Message, "Photofacette", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }
        inst = new Installation { Dossier = dossier.Text, Sources = Programme.Valeur("/sources"), Fidelite = fidelite.Checked, Relief = relief.Checked, Bureau = bureau.Checked };
        inst.Titre = t => Dit(delegate { lTitre.Text = t; });
        int dernier = 0;
        inst.Detail = t =>
        {
            int ici = Environment.TickCount;
            if (t != "" && Math.Abs(ici - dernier) < 100) return;  // pip et Hugging Face ecrivent bien plus vite qu'on ne lit
            dernier = ici;
            Dit(delegate { lDetail.Text = t; });
        };
        inst.Avance = p => Dit(delegate { barre.Valeur = p; });
        enCours = true;
        langue.Enabled = installer.Visible = choix.Visible = false;
        travail.Visible = true;
        Thread fil = new Thread(Travaille);
        fil.IsBackground = true;
        fil.Start();
    }

    void Dit(Action a) { try { BeginInvoke(a); } catch (InvalidOperationException) { } }

    void Travaille()
    {
        string erreur = null;
        try { inst.Fais(); }
        catch (Exception e) { erreur = (e is Souci ? "" : e.GetType().Name + " : ") + e.Message; }
        Dit(delegate
        {
            enCours = false;
            Reussi = erreur == null;
            if (Programme.Option("/auto")) { if (erreur != null) File.AppendAllText(Path.Combine(Path.GetTempPath(), "photofacette-setup-erreur.txt"), erreur + "\r\n"); Close(); return; }
            if (Reussi)
            {
                barre.Valeur = 1;
                lTitre.Text = T("Photofacette est installée", "Photofacette is installed");
                lDetail.Text = "";
                lConseil.Text = T("Tu la retrouveras dans le menu Démarrer. Tes modèles seront dans le dossier « sorties » :\n", "You will find it in the Start menu. Your models will be in the \"sorties\" folder:\n") + Path.Combine(inst.Dossier, "sorties");
                installer.Text = T("Ouvrir Photofacette", "Open Photofacette");
                installer.Visible = true;
                fermer.Text = T("Fermer", "Close");
                return;
            }
            MessageBox.Show(this, erreur + "\n\n" + T("Tout est écrit dans :\n", "Everything is written in:\n") + inst.Journal, "Photofacette", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            travail.Visible = false;
            choix.Visible = installer.Visible = langue.Enabled = true;
        });
    }

    void Ouvre()
    {
        Process.Start("explorer.exe", "\"" + Path.Combine(inst.Dossier, "Photofacette.exe") + "\"");  // par l'explorateur : Photofacette ne doit pas s'arreter avec l'installateur
        Close();
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        if (enCours && e.CloseReason == CloseReason.UserClosing
            && MessageBox.Show(this, T("Arrêter l'installation ? Tu pourras la reprendre plus tard.", "Stop the installation? You can go on with it later."), "Photofacette", MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button2) != DialogResult.Yes)
            e.Cancel = true;
        base.OnFormClosing(e);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        Graphics g = e.Graphics;
        float k = ClientSize.Width / 620f;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.InterpolationMode = InterpolationMode.HighQualityBicubic;
        using (SolidBrush b = new SolidBrush(Encre)) g.FillRectangle(b, 0, 0, ClientSize.Width, 96 * k);
        g.DrawImage(logo, 24 * k, 18 * k, 60 * k, 60 * k);
        using (Font nom = new Font("Segoe UI Semibold", 17f))
        using (Font petit = new Font("Segoe UI", 9.75f))
        {
            TextRenderer.DrawText(g, "Photofacette", nom, new Point((int)(96 * k), (int)(16 * k)), Color.White);
            TextRenderer.DrawText(g, T("Tes photos deviennent un modèle 3D", "Your photos become a 3D model"), petit, new Point((int)(98 * k), (int)(52 * k)), Gris);
        }
    }
}

class Barre : Control
{
    double valeur;
    public Barre() { DoubleBuffered = true; }
    public double Valeur { set { valeur = value; Invalidate(); } }
    protected override void OnPaint(PaintEventArgs e)
    {
        using (SolidBrush b = new SolidBrush(Color.FromArgb(225, 230, 240))) e.Graphics.FillRectangle(b, ClientRectangle);
        using (SolidBrush b = new SolidBrush(Color.FromArgb(238, 155, 0))) e.Graphics.FillRectangle(b, 0, 0, (float)(Width * valeur), Height);
    }
}

/// Met l'installateur et tout ce qu'il lance dans un meme groupe Windows, arrete d'un bloc a la fermeture.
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
