from pathlib import Path
import html

OUT = Path(__file__).resolve().parents[1]
W, H = 1200, 1500
blue='#1769c2'; pale='#eef5fd'; gray='#687383'; dark='#17202b'; line='#b9c5d3'

def esc(s): return html.escape(s)
def text(x,y,s,size=20,bold=False,fill=dark,anchor='middle'):
    return f'<text x="{x}" y="{y}" font-family="Arial,Helvetica,sans-serif" font-size="{size}" font-weight="{"700" if bold else "400"}" fill="{fill}" text-anchor="{anchor}">{esc(s)}</text>'
def multi(x,y,lines,size=20,bold=False,fill=dark,anchor='middle',dy=24):
    return ''.join(text(x,y+i*dy,s,size,bold,fill,anchor) for i,s in enumerate(lines))
def box(x,y,w,h,fill='white',stroke=line,r=10): return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
def arrow(x1,y1,x2,y2): return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{blue}" stroke-width="3" marker-end="url(#a)"/>'

S=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1500" viewBox="0 0 1200 1500">',
   '<defs><marker id="a" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto"><path d="M0,0 L8,3 L0,6 z" fill="#1769c2"/></marker></defs>', '<rect width="1200" height="1500" fill="white"/>']
# A
S += [text(28,48,'A',28,True), text(76,48,'Input overview',30,True,'#111','start')]
for x,w,title in [(24,300,'Participants'),(420,300,'5 reading passages'),(816,360,'Sentence-level eye-movement features')]:
    S += [box(x,76,w,220,pale), text(x+w/2,110,title,20,True)]
S += [text(174,153,'Lower proficiency (n=25)',15,False,dark),text(174,178,'Higher proficiency (n=29)',15,False,dark),text(174,240,'●   ●   ●',26,False,blue)]
S += [text(570,142,'S1   Mars is called the Red Planet.',15,False,dark),text(570,172,'S2   Its atmosphere is thin and cold.',15,False,dark),text(570,202,'S3   Two moons orbit Mars.',15,False,dark),text(570,232,'S4   Rovers explore its surface.',15,False,dark),text(570,264,'…',18,False,gray)]
headers=['Fixation count','Fixation duration','Regression-out count','Skip count']; vals=[['11','842','2','0'],['9','763','1','1'],['13','921','3','0'],['10','777','2','0']]
for i,h in enumerate(headers):
    x=828+i*84; S += [box(x,130,84,44,'#dcecff',line,0), multi(x+42,148,h.split(' '),12,True,dark,dy=13)]
for r,row in enumerate(vals):
    for c,v in enumerate(row): S += [box(828+c*84,174+r*28,84,28,'white',line,0),text(870+c*84,193+r*28,v,13)]
S += [text(816,324,'+ 4 corresponding missingness indicators',14,False,gray,'start'),arrow(324,186,408,186),arrow(724,186,806,186)]
# B
S += [text(28,380,'B',28,True),text(76,380,'Sentence-sequence BiLSTM framework',30,True,'#111','start')]
stages=[('Input sequence','(S×8)'),('Padding mask',''),('BiLSTM',''),('Sentence logits',''),('Masked mean pooling',''),('Passage logits','')]
xs=[36,210,350,500,650,860]; ws=[140,100,120,120,170,130]
for (a,b),x,w in zip(stages,xs,ws): S += [text(x+w/2,430,a,17,True),text(x+w/2,452,b,15,False,gray)]
for i,x in enumerate(xs[:-1]): S += [arrow(x+ws[i]+8,548,xs[i+1]-8,548)]
S += [box(60,478,110,130,'white',line,0), multi(115,505,['S1  F1 F2 … F8','S2  □ □ □ □','S3  □ □ □ □','…'],13,False,dark,'start',24),box(230,478,62,130,'white',line,0),multi(261,510,['1','1','1','0'],15,False,dark,dy=25),box(370,478,100,130,pale,blue),multi(420,520,['↔  ○  ↔','  ↓','↔  ○  ↔','  ⋮','↔  ○  ↔'],20,False,blue,dy=22),box(520,478,70,130,'white',line,0),multi(555,505,['z1','z2','z3','…'],16,False,dark,dy=25),box(670,490,150,95,pale,blue),multi(745,528,['z_p = (1/S_p)','Σ_s z_ps'],17,False,dark,dy=26),box(880,500,110,75,pale,blue),text(935,540,'z_p',22,False,dark)]
S += [text(940,650,'Available passage logits',18,True),box(820,680,90,55,pale,blue),box(930,680,90,55,pale,blue),box(1040,680,90,55,pale,blue),text(865,715,'z(1)',17),text(975,715,'z(2)',17),text(1085,715,'z(P)',17),arrow(935,575,935,650),text(600,760,'Mean across passages',18,True),box(465,790,270,90,pale,blue),text(600,825,'z̄_i = (1/P_i) Σ_p z_ip',18),arrow(820,707,735,830),box(800,790,330,90,pale,blue),text(965,825,'P_i(higher) = softmax(z̄_i)_higher',16),arrow(735,835,795,835)]
# C/D
S += [text(28,960,'C',28,True),text(76,960,'Sentence-level PRPS',25,True,'#111','start'),text(76,990,'Mean out-of-fold P(higher) across 5 repeats',15,False,blue,'start'),text(690,960,'D',28,True),text(738,960,'Participant-level prediction',25,True,'#111','start'),text(738,990,'Higher-proficiency probability',15,False,blue,'start')]
S += [box(45,1020,540,350,'white',line),box(650,1020,505,350,'white',line),text(315,1085,'P(higher)',16,False,gray),text(315,1320,'Sentence order',16,False,gray)]
pts=[(90,1260),(135,1225),(180,1240),(225,1170),(270,1210),(315,1140),(360,1180),(405,1125),(450,1170),(495,1140),(540,1190)]
S += ['<polyline points="'+' '.join(f'{x},{y}' for x,y in pts)+'" fill="none" stroke="'+blue+'" stroke-width="4"/>'] + [f'<circle cx="{x}" cy="{y}" r="5" fill="{blue}"/>' for x,y in pts]
S += [text(900,1170,'0',16),text(1020,1170,'0.5',16),text(1140,1170,'1',16),f'<line x1="900" y1="1140" x2="1140" y2="1140" stroke="{dark}" stroke-width="2"/>',f'<line x1="900" y1="1128" x2="900" y2="1152" stroke="{dark}" stroke-width="2"/>',f'<line x1="1020" y1="1128" x2="1020" y2="1152" stroke="{dark}" stroke-width="2"/>',f'<line x1="1140" y1="1128" x2="1140" y2="1152" stroke="{dark}" stroke-width="2"/>',f'<circle cx="1068" cy="1140" r="14" fill="{blue}"/>',text(1020,1210,'Probability',18)]
S += ['</svg>']
(OUT/'Figure1_journal_style.svg').write_text(''.join(S),encoding='utf-8')
print(OUT/'Figure1_journal_style.svg')
