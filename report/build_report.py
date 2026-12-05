"""Builds the project report (PDF) from the results in ../results.
Run:  uv run --no-project --with reportlab --with pandas python report/build_report.py [output.pdf]
"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                KeepTogether)

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / 'results', ROOT / 'results' / 'figures'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'report' / 'Report_Skin_Type_Bias.pdf'

# DejaVu ships with matplotlib and covers − ≥ α etc.
TTF = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'
for name, f in [('Serif', 'DejaVuSerif.ttf'), ('Serif-B', 'DejaVuSerif-Bold.ttf'), ('Serif-I', 'DejaVuSerif-Italic.ttf'),
                ('Sans', 'DejaVuSans.ttf'), ('Sans-B', 'DejaVuSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(TTF / f)))
pdfmetrics.registerFontFamily('Serif', normal='Serif', bold='Serif-B', italic='Serif-I', boldItalic='Serif-B')

INK, MUTED = colors.HexColor('#1a1a1a'), colors.HexColor('#555555')
body = ParagraphStyle('body', fontName='Serif', fontSize=9.2, leading=12.4, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=4)
bullet = ParagraphStyle('bullet', parent=body, leftIndent=11, bulletIndent=2, spaceAfter=2)
h1 = ParagraphStyle('h1', fontName='Sans-B', fontSize=11.5, leading=14, spaceBefore=8, spaceAfter=4, textColor=INK)
h2 = ParagraphStyle('h2', fontName='Sans-B', fontSize=9.6, leading=12, spaceBefore=4, spaceAfter=2, textColor=INK)
cap = ParagraphStyle('cap', fontName='Sans', fontSize=7.6, leading=9.6, textColor=MUTED, spaceBefore=2, spaceAfter=7)
title = ParagraphStyle('title', fontName='Sans-B', fontSize=15, leading=19, alignment=TA_CENTER, spaceAfter=4)
sub = ParagraphStyle('sub', fontName='Sans', fontSize=9, leading=12, alignment=TA_CENTER, textColor=MUTED)
ref = ParagraphStyle('ref', parent=body, fontSize=7.8, leading=10, leftIndent=12, firstLineIndent=-12, spaceAfter=1.5, alignment=0)
cell = ParagraphStyle('cell', fontName='Sans', fontSize=7.4, leading=9, wordWrap=None)
cellb = ParagraphStyle('cellb', parent=cell, fontName='Sans-B')

P = lambda t, s=body: Paragraph(t, s)
B = lambda t: Paragraph(t, bullet, bulletText='•')

def fig(path, width_cm, caption):
    img = Image(str(path))
    w = width_cm * cm
    img.drawWidth, img.drawHeight = w, w * img.imageHeight / img.imageWidth
    return KeepTogether([img, P(caption, cap)])

def table(rows, widths, header_rows=1):
    data = [[Paragraph(str(c), cellb if r < header_rows else cell) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], hAlign='CENTER')
    t.setStyle(TableStyle([
        ('LINEABOVE', (0, 0), (-1, 0), 0.8, INK), ('LINEBELOW', (0, header_rows - 1), (-1, header_rows - 1), 0.5, INK),
        ('LINEBELOW', (0, -1), (-1, -1), 0.8, INK), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 3), ('RIGHTPADDING', (0, 0), (-1, -1), 3), ('TOPPADDING', (0, 0), (-1, -1), 1.6), ('BOTTOMPADDING', (0, 0), (-1, -1), 1.6)]))
    return t

# ---------- numbers from the results ----------
m = pd.read_csv(RES / 'metrics.csv').set_index(['experiment', 'group'])
gaps = pd.read_csv(RES / 'gaps.csv', header=0, names=['exp', 'cmp', 'metric', 'gap', 'lo', 'hi'])
imp = pd.read_csv(RES / 'improvement_mixed_vs_light_only.csv', header=0, names=['group', 'metric', 'diff', 'lo', 'hi'])
meta = pd.read_csv(ROOT / 'data' / 'metadata.csv')

def v(exp, grp, k, ci=False):
    r = m.loc[(exp, grp)]
    return f'{r[k]:.2f} [{r[k + "_lo"]:.2f}–{r[k + "_hi"]:.2f}]' if ci else f'{r[k]:.2f}'

def pp(x):  # difference in percentage points with sign
    return f'{round(x * 100, 1) + 0.0:+.1f}'.replace('-', '−')  # + 0.0 avoids '−0.0'

def gap(exp, grp, k):
    r = gaps[(gaps.exp == exp) & (gaps.cmp == f'Light − {grp}') & (gaps.metric == k)].iloc[0]
    return f'{pp(r.gap)} [{pp(r.lo)}, {pp(r.hi)}]'

def dif(grp, k):
    r = imp[(imp.group == grp) & (imp.metric == k)].iloc[0]
    return f'{pp(r["diff"])} [{pp(r.lo)}, {pp(r.hi)}]'

n_all, n_dark = len(meta), int((meta.group == 'dark').sum())
N = lambda x: f'{x:,}'.replace(',', '’')  # Swiss thousands separator
n_vi = int((meta.fitzpatrick_scale == 6).sum())
L, D, DD = 'Light (I–III)', 'Dark (IV–VI)', 'Dark (V–VI)'

# ---------- content ----------
s = []
s += [P('Hautfarben-Bias in der KI-gestützten Klassifikation von Hautläsionen', title),
      P('Ein CNN, trainiert auf hellen Hauttypen (Fitzpatrick I–III), evaluiert auf dunklen (IV–VI)', sub),
      P('Henry Eschenmoser · Moritz Renkl  |  Digital Health HS26, ZHAW School of Engineering  |  Dozent: Javier Montoya  |  Dezember 2026', sub),
      Spacer(1, 8)]

s += [P('1  Einleitung', h1),
      P('Hautkrebs gehört zu den häufigsten Krebsarten. Ob eine Läsion früh erkannt wird, entscheidet wesentlich über die Prognose. '
        'Convolutional Neural Networks (CNNs) erreichen bei der Klassifikation von Hautläsionen in Studien das Niveau von Dermatologinnen und Dermatologen '
        '[Esteva 2017] und werden zunehmend als Entscheidungshilfe und in Konsumenten-Apps eingesetzt. Ein Modell kann aber nur so gut verallgemeinern, '
        'wie seine Trainingsdaten die Patientenpopulation abbilden. Öffentliche dermatologische Datensätze enthalten überwiegend Bilder heller Haut. '
        'Der Hauttyp ist oft gar nicht dokumentiert, und dunkle Hauttypen sind kaum vertreten [Wen 2022]. Schon 2018 wurde gewarnt, dass KI so bestehende '
        'Ungleichheiten in der Dermatologie verstärken könnte [Adamson &amp; Smith 2018]. Auf dem diversen DDI-Datensatz schnitten etablierte Modelle '
        'auf den Hauttypen V–VI tatsächlich deutlich schlechter ab [Daneshjou 2022].'),
      P(f'Auch im von uns genutzten Datensatz zeigt sich diese Schieflage. Von {N(n_all)} Bildern neoplastischer Läsionen stammen nur '
        f'{n_dark / n_all:.0%} von Hauttyp IV–VI, und nur {n_vi} Bilder ({n_vi / n_all:.1%}) von Hauttyp VI (Abb. 1). '
        'Wir untersuchen deshalb experimentell, was diese Unterrepräsentation für die Leistung eines CNN konkret bedeutet.'),
      fig(FIG / '01_dataset_distribution.png', 9.5,
          'Abb. 1: Verteilung der verwendeten Bilder (Fitzpatrick17k-C, benign/malignant) nach Fitzpatrick-Hauttyp. '
          'Grau hinterlegt: Hauttypen, die in Experiment A nicht im Training vorkommen.')]

s += [P('2  KI-Konzepte', h1),
      P('2.1  Convolutional Neural Networks', h2),
      P('Ein CNN verarbeitet ein Bild mit gelernten Faltungsfiltern, die lokal über das Bild geschoben werden. Dank geteilter Gewichte (weight sharing) '
        'erkennt ein Filter dasselbe Muster an jeder Position. Pooling bzw. Strides verkleinern die Auflösung schrittweise. So entsteht eine Hierarchie von '
        'Merkmalen: Frühe Schichten reagieren auf Kanten und Farbübergänge, tiefere auf Texturen und Formen, etwa unregelmässige Ränder oder '
        'Pigmentnetze einer Läsion. Residual Networks (ResNets) fügen Abkürzungsverbindungen (skip connections) ein, die den Gradientenfluss stabilisieren '
        'und damit sehr tiefe Netze trainierbar machen [He 2016]. Ein Klassifikationskopf bildet die Merkmale auf eine Ausgabe ab. Bei uns ist das ein '
        'einzelnes Logit, das über die Sigmoid-Funktion zur Wahrscheinlichkeit «maligne» wird.'),
      P('2.2  Transfer Learning', h2),
      P('Medizinische Datensätze sind klein. Wir trainieren mit rund 1’700 Bildern. Ein CNN von Grund auf zu trainieren, würde dabei stark überanpassen. '
        'Beim Transfer Learning übernimmt man deshalb die Gewichte eines auf ImageNet (1.2 Mio. Alltagsbilder) vortrainierten Netzes. Dessen generische '
        'Merkmale wie Kanten und Texturen sind auch für Hautbilder nützlich. Anschliessend wird das Netz mit kleiner Lernrate auf die neue Aufgabe '
        'angepasst (Fine-Tuning). Wir passen alle Schichten an, weil sich klinische Fotos deutlich von ImageNet unterscheiden.'),
      P('2.3  Bias und Fairness im Machine Learning', h2),
      P('Ein Modell lernt die Verteilung seiner Trainingsdaten. Ist eine Gruppe unterrepräsentiert (<i>Representation Bias</i>), sieht das Modell zu wenige '
        'Beispiele, um für sie robuste Merkmale zu lernen. Unterscheidet sich die Testverteilung von der Trainingsverteilung (<i>Distribution Shift</i>), '
        'sinkt die Leistung. Auf dunkler Haut sehen Läsionen anders aus: Kontraste sind geringer und Rötungen weniger sichtbar. '
        'Zusätzlich entsteht <i>Measurement Bias</i>, wenn Labels wie der Hauttyp selbst ungenau sind. Fairness messen wir gruppenweise. '
        'Gemäss dem Kriterium <i>Equal Opportunity</i> [Hardt 2016] sollte die Richtig-Positiv-Rate, hier die Sensitivität, in allen Gruppen gleich hoch sein. '
        'Klinisch ist genau das relevant: Eine übersehene Malignität ist der folgenschwerste Fehler. Die AUC misst dagegen schwellenunabhängig, wie gut das '
        'Modell maligne über benigne Fälle rangiert. Sensitivität und Spezifität hängen zusätzlich von der gewählten Entscheidungsschwelle ab.')]

s += [P('3  Projektziel', h1),
      P('Wir quantifizieren den Skin-Type-Bias eines CNN für die Unterscheidung <b>benign vs. maligne</b> und beantworten zwei Fragen:'),
      B('<b>F1:</b> Wie stark verschlechtert sich ein ausschliesslich auf Hauttyp I–III trainiertes Modell auf Hauttyp IV–VI, insbesondere bei der Sensitivität?'),
      B('<b>F2:</b> Schliesst sich die Lücke, wenn bei gleicher Datenmenge dunkle Haut im Training vertreten ist?')]

s += [P('4  Methodik', h1),
      P('<b>Daten.</b> Fitzpatrick17k [Groh 2021] umfasst 16’577 klinische Bilder mit Diagnosen und einem von Annotatoren geschätzten Fitzpatrick-Hauttyp. '
        'Wir verwenden die bereinigte Teilmenge Fitzpatrick17k-C [Abhishek 2024] ohne Duplikate und fehlerhafte Bilder. Davon nehmen wir die neoplastischen '
        f'Läsionen mit bekanntem Hauttyp: {N(n_all)} Bilder, {N(int((meta.y == 0).sum()))} benigne und {N(int(meta.y.sum()))} maligne. ' +
        'Weil die Original-URLs nicht mehr funktionieren, laden wir die Bilder aus einem öffentlichen Mirror auf Hugging Face.'),
      P('<b>Split.</b> Die hellen Hauttypen I–III teilen wir stratifiziert nach Label × Hauttyp in 70 % Training, 15 % Validierung und 15 % Test. '
        'Die dunklen Hauttypen IV–VI teilen wir 50/50 in einen Pool und einen Testsatz. Validierung und Schwellenwahl verwenden nur helle Haut. '
        'Das bildet den realistischen Fall ab, dass Entwickler keine Daten dunkler Haut haben. Weil Typ IV 63 % des dunklen Testsatzes ausmacht und '
        'optisch nahe bei Typ III liegt, werten wir V–VI zusätzlich als eigene Gruppe aus.'),
      P('<b>Experimente.</b> <i>A (light_only):</i> Training auf 1’679 Bildern von Typ I–III. <i>B (mixed, Kontrolle):</i> gleich viele Trainingsbilder, '
        'davon 343 helle durch den dunklen Pool ersetzt (20 % dunkel). Beide Modelle werden auf <i>denselben</i> Testbildern bewertet: '
        '360 helle und 344 dunkle, davon 127 vom Typ V–VI.'),
      P('<b>Modell und Training.</b> Wir verwenden ResNet-18 mit ImageNet-Gewichten und ersetzen den Klassifikationskopf durch eine lineare Schicht mit einem Logit. '
        'Trainiert wird mit Binary Cross-Entropy, AdamW (Lernrate 10<super>−4</super>, Weight Decay 10<super>−4</super>) und Cosine-Schedule über 12 Epochen, '
        'Batch-Grösse 16. Wir behalten den Checkpoint mit der besten Validierungs-AUC (Early Stopping). Die Bilder werden auf 224 × 224 Pixel gebracht und mit '
        'ImageNet-Werten normalisiert. Als Augmentation nutzen wir Random Resized Crop, Flips, Rotation sowie leichte Helligkeits- und Kontraständerungen. '
        'Auf Farbton- und Sättigungs-Jitter verzichten wir bewusst, weil er die Hautfarbe künstlich verändern und die Fragestellung verfälschen würde. '
        'Ein ResNet-50 passte nicht in die 8 GB Arbeitsspeicher unserer Hardware (Apple M1).'),
      P('<b>Evaluation.</b> Die Entscheidungsschwelle bestimmen wir mit dem Youden-Index auf der hellen Validierungsmenge und wenden sie unverändert auf alle '
        'Gruppen an, wie es auch ein ausgeliefertes System tun würde. Wir berichten Accuracy, Sensitivität, Spezifität und AUC pro Gruppe und pro Hauttyp. '
        'Jedes Experiment wird mit drei Seeds trainiert, berichtet wird der Mittelwert. 95 %-Konfidenzintervalle (KI) stammen aus 1’000 Bootstrap-Stichproben '
        'des Testsatzes. Für Unterschiede zwischen den Gruppen ziehen wir die Stichproben in beiden Gruppen unabhängig. Für den Vergleich B − A verwenden wir '
        'einen gepaarten Bootstrap, weil beide Modelle dieselben Bilder bewerten.')]

rows = [['Experiment', 'Testgruppe', 'n', 'Accuracy', 'Sensitivität', 'Spezifität', 'AUC']]
for exp, lab in [('light_only', 'A: nur hell'), ('mixed', 'B: gemischt')]:
    for g, gl in [(L, 'hell (I–III)'), (D, 'dunkel (IV–VI)'), (DD, 'dunkel (V–VI)')]:
        rows.append([lab if g == L else '', gl, int(m.loc[(exp, g), 'n'])] + [v(exp, g, k, ci=True) for k in ['accuracy', 'sensitivity', 'specificity', 'auc']])

s += [KeepTogether([P('5  Resultate', h1), P('Tab. 1: Leistung pro Testgruppe (Mittelwert über 3 Seeds, [95 %-KI]).', cap),
                    table(rows, [2.2, 2.3, 0.9, 2.9, 2.9, 2.9, 2.9])]),
      Spacer(1, 6),
      P(f'<b>F1: Ein Bias ist vorhanden und konzentriert sich auf die dunkelsten Hauttypen.</b> Modell A erreicht auf heller Haut eine Sensitivität von '
        f'{v("light_only", L, "sensitivity")}, auf Typ IV–VI {v("light_only", D, "sensitivity")} und auf Typ V–VI nur {v("light_only", DD, "sensitivity")}. '
        f'Die Sensitivitäts-Lücke beträgt {gap("light_only", "Dark (IV–VI)", "sensitivity")} Prozentpunkte (Pp) für IV–VI und '
        f'{gap("light_only", "Dark (V–VI)", "sensitivity")} Pp für V–VI. Beide KI schliessen 0 aus. Bei dunkler Haut bleibt also etwa jede dritte '
        'Malignität unerkannt, bei heller Haut etwa jede sechste. '
        f'Die AUC sinkt von {v("light_only", L, "auc")} auf {v("light_only", DD, "auc")} (V–VI). Diese Lücke von {gap("light_only", "Dark (V–VI)", "auc")} Pp '
        'ist wegen der kleinen Gruppe nicht signifikant. Abb. 2 zeigt den Verlauf über die einzelnen Hauttypen: '
        f'Typ I–IV liegen ähnlich (AUC 0.85–0.87), danach fällt die Leistung ab, auf {v("light_only", "FST 5", "auc")} für Typ V und {v("light_only", "FST 6", "auc")} für Typ VI.'),
      fig(FIG / '06_metrics_by_fitzpatrick.png', 17,
          'Abb. 2: Experiment A nach Fitzpatrick-Hauttyp (Mittelwert über 3 Seeds, Fehlerbalken = 95 %-Bootstrap-KI). Links der gepunkteten Linie: '
          'Hauttypen im Training, rechts: ungesehene Hauttypen. Typ VI umfasst nur 34 Testbilder.'),
      P('Auffällig ist, dass die Spezifität auf dunkler Haut nicht sinkt, während die Sensitivität abnimmt. Die Vorhersagen verschieben sich auf dunkler Haut '
        'also in Richtung «benigne». Die Schwelle, die auf heller Haut gewählt wurde, ist für dunkle Haut zu hoch. Aggregierte Kennzahlen verdecken das: '
        'Über alle Testbilder hinweg wirkt das Modell solide.')]

rows2 = [['Vergleich', 'Gruppe', 'Sensitivität', 'Spezifität', 'AUC']]
for grp, gl in [('Dark (IV–VI)', 'IV–VI'), ('Dark (V–VI)', 'V–VI')]:
    rows2.append(['A: hell − dunkel' if gl == 'IV–VI' else '', gl] + [gap('light_only', grp, k) for k in ['sensitivity', 'specificity', 'auc']])
for grp, gl in [('Dark (IV–VI)', 'IV–VI'), ('Dark (V–VI)', 'V–VI')]:
    rows2.append(['B: hell − dunkel' if gl == 'IV–VI' else '', gl] + [gap('mixed', grp, k) for k in ['sensitivity', 'specificity', 'auc']])
for grp, gl in [(L, 'I–III'), (D, 'IV–VI'), (DD, 'V–VI')]:
    rows2.append(['B − A (gepaart)' if gl == 'I–III' else '', gl] + [dif(grp, k) for k in ['sensitivity', 'specificity', 'auc']])

s += [P(f'<b>F2: Repräsentation schliesst die Lücke.</b> Ersetzt man 20 % der Trainingsbilder durch Bilder dunkler Haut, steigt die AUC auf Typ V–VI um '
        f'{dif(DD, "auc")} Pp und die Sensitivität um {dif(DD, "sensitivity")} Pp. Beide Verbesserungen sind signifikant. Auf heller Haut ändert sich die AUC '
        f'kaum ({dif(L, "auc")} Pp). Gemischte Daten kosten die bisher gut versorgte Gruppe also praktisch nichts. In Modell B ist keine Sensitivitäts-Lücke '
        f'mehr messbar ({gap("mixed", "Dark (V–VI)", "sensitivity")} Pp für V–VI). Die Streuung zwischen den Seeds ist klein (AUC-SD 0.002–0.05), '
        'die Effekte sind also kein Zufall eines einzelnen Trainingslaufs.'),
      KeepTogether([P('Tab. 2: Differenzen in Prozentpunkten [95 %-KI]. Ein KI, das 0 nicht enthält, bedeutet einen signifikanten Unterschied (α = 5 %).', cap),
                    table(rows2, [3.0, 1.6, 4.0, 4.0, 4.0])]),
      Spacer(1, 6),
      fig(FIG / '07_experiment_comparison.png', 17,
          'Abb. 3: Experiment A (nur helle Haut) vs. B (gemischt) auf denselben Testbildern. Gleiche Trainingsgrösse; Fehlerbalken = 95 %-KI.')]

s += [P('6  Ethische und gesellschaftliche Implikationen', h1),
      P('<b>Patientensicherheit und Health Equity.</b> Bei Menschen mit dunkler Haut wird Hautkrebs ohnehin häufiger erst in fortgeschrittenem Stadium erkannt. '
        'Ein System, das gerade bei ihnen mehr Malignome übersieht, verstärkt diese Ungleichheit. Das gilt besonders dort, wo es als Triage-Werkzeug '
        'entscheidet, wer überhaupt zur Fachperson geschickt wird. Der Schaden ist ungleich verteilt: Falsch-Negative treffen die unterrepräsentierte Gruppe überproportional.'),
      P('<b>Aggregierte Metriken verschleiern Bias.</b> Unser erster Auswertungsschritt fasste IV–VI zusammen und zeigte keine signifikante Lücke. '
        'Erst die feinere Aufteilung machte den Effekt sichtbar. Hersteller und Studien sollten Leistung deshalb verpflichtend pro Untergruppe und mit '
        'Konfidenzintervallen ausweisen. Ein Gesamtwert wie «AUC 0.85» ist für Fairness-Aussagen wertlos.'),
      P('<b>Qualität des Merkmals «Hauttyp».</b> Die Fitzpatrick-Skala wurde für die UV-Empfindlichkeit entwickelt, nicht für die Beschreibung der Hautfarbe '
        '[Fitzpatrick 1988]. In Fitzpatrick17k stammen die Hauttypen zudem aus Crowd-Annotationen. Gruppenzugehörigkeiten sind also selbst verrauscht. '
        'Objektivere Masse wie der Individual Typology Angle oder feinere Skalen sollten ergänzend verwendet werden.'),
      P('<b>Regulatorische Aspekte.</b> KI-basierte Diagnosesoftware ist ein Medizinprodukt (EU-MDR 2017/745, in der Schweiz die MepV unter Aufsicht von Swissmedic). '
        'Unter dem EU AI Act (Verordnung 2024/1689) gilt sie als Hochrisiko-KI-System. Art. 10 verlangt, dass Trainings-, Validierungs- und Testdaten '
        'relevant und hinreichend repräsentativ sind und auf mögliche Verzerrungen untersucht werden. Unser Experiment A würde diese Anforderung offensichtlich '
        'verfehlen. Die Schweiz übernimmt den AI Act nicht direkt, Schweizer Hersteller, die in die EU liefern, sind aber faktisch daran gebunden.'),
      P('<b>Datenschutz und Datenerhebung.</b> Mehr Diversität erfordert mehr Gesundheitsdaten von bisher unterrepräsentierten Gruppen. Diese Daten müssen mit '
        'informierter Einwilligung, transparent und unter Beteiligung der betroffenen Gemeinschaften erhoben werden, damit nicht neue Ausbeutung entsteht.')]

s += [P('7  Fazit und Ausblick', h1),
      P('Ein nur auf heller Haut trainiertes CNN übersieht auf dunkler Haut signifikant mehr maligne Läsionen. Am stärksten betroffen sind die Hauttypen V–VI '
        '(Sensitivität 0.70 statt 0.83). Mischt man bei gleicher Datenmenge 20 % Bilder dunkler Haut bei, verschwindet die Lücke, ohne dass helle Haut schlechter '
        'abschneidet. Der Bias ist damit primär ein Datenproblem und durch repräsentative Daten behebbar. Er bleibt aber unsichtbar, solange man nicht gezielt '
        'pro Untergruppe misst.'),
      P('<b>Limitationen und Ausblick.</b> Wir haben einen Daten-Split und eine Architektur untersucht. Typ VI ist mit 34 Testbildern sehr klein. '
        'Bildquelle und Diagnose-Mix unterscheiden sich zwischen den Hauttypen, ein Teil des Effekts kann daher allgemeiner Dataset-Shift sein. '
        'Die dunklen Bilder in Experiment B stammen aus derselben Verteilung wie der Testsatz, was die Verbesserung eher optimistisch macht. '
        'Nächste Schritte wären ein externer Test auf dem DDI-Datensatz [Daneshjou 2022], Grad-CAM-Analysen (worauf schaut das Modell bei dunkler Haut?), '
        'gruppenbewusste Kalibrierung der Schwelle sowie Augmentierungen, die Hauttöne gezielt variieren.'),
      P('<b>Reflexion.</b> Unser erster Durchlauf mit einem Seed und der Gruppe IV–VI deutete auf «kein signifikanter Bias» hin. Hätten wir dort aufgehört, '
        'wären wir zum falschen Schluss gekommen. Erst mehrere Seeds und eine feinere Gruppierung haben das Bild geklärt. Daraus nehmen wir mit, dass '
        'Fairness-Analysen bewusst geplante Untergruppen und Unsicherheitsangaben brauchen. Praktisch haben wir gelernt, wie fragil Reproduzierbarkeit ist: '
        'Die Original-Bild-URLs sind tot, und unser ursprüngliches ResNet-50 sprengte den Arbeitsspeicher. Beides hat uns gezwungen, die Pipeline '
        'robuster und einfacher zu machen.')]

refs = [
    'Abhishek, K., Jain, A., &amp; Hamarneh, G. (2024). Investigating the quality of DermaMNIST and Fitzpatrick17k dermatological image datasets. arXiv:2401.14497.',
    'Adamson, A. S., &amp; Smith, A. (2018). Machine learning and health care disparities in dermatology. <i>JAMA Dermatology</i>, 154(11), 1247–1248.',
    'Daneshjou, R., Vodrahalli, K., Novoa, R. A., et al. (2022). Disparities in dermatology AI performance on a diverse, curated clinical image set. <i>Science Advances</i>, 8(32), eabq6147.',
    'Esteva, A., Kuprel, B., Novoa, R. A., et al. (2017). Dermatologist-level classification of skin cancer with deep neural networks. <i>Nature</i>, 542, 115–118.',
    'Europäische Union (2024). Verordnung (EU) 2024/1689 (Artificial Intelligence Act). Amtsblatt der EU.',
    'Fitzpatrick, T. B. (1988). The validity and practicality of sun-reactive skin types I through VI. <i>Archives of Dermatology</i>, 124(6), 869–871.',
    'Groh, M., Harris, C., Soenksen, L., et al. (2021). Evaluating deep neural networks trained on clinical images in dermatology with the Fitzpatrick 17k dataset. <i>CVPR Workshops</i>, 1820–1828.',
    'Hardt, M., Price, E., &amp; Srebro, N. (2016). Equality of opportunity in supervised learning. <i>Advances in Neural Information Processing Systems</i>, 29.',
    'He, K., Zhang, X., Ren, S., &amp; Sun, J. (2016). Deep residual learning for image recognition. <i>CVPR</i>, 770–778.',
    'Wen, D., Khan, S. M., Ji Xu, A., et al. (2022). Characteristics of publicly available skin cancer image datasets: a systematic review. <i>The Lancet Digital Health</i>, 4(1), e64–e74.',
]
s += [P('Literatur', h1)] + [P(r, ref) for r in refs]

def footer(c, doc):
    c.saveState(); c.setFont('Sans', 7); c.setFillColor(MUTED)
    c.drawString(2 * cm, 1.2 * cm, 'Eschenmoser & Renkl · Skin-Type Bias in der Hautläsions-Klassifikation')
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page)); c.restoreState()

OUT.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title='Hautfarben-Bias in der KI-gestützten Klassifikation von Hautläsionen', author='Henry Eschenmoser, Moritz Renkl')
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print(OUT)
