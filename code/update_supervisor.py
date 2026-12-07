"""Update the supervisor on the existing RUL report and presentation.
Usage: python update_supervisor.py --source PATH --output PATH
Source must contain the report and PPTX (flat, or in paper/ and slides/).
PDF exports can be regenerated using LibreOffice or Microsoft Office.
"""
from pathlib import Path
import argparse
from docx import Document
from docx.shared import Pt
from pptx import Presentation
from pptx.util import Inches, Pt as PPTPt
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_AUTO_SIZE

NAME='Prakash Marimuthu'
DETAILS=['Assistant Professor','Department of Mechanical Engineering','Amrita School of Engineering','Amrita Vishwa Vidyapeetham','Bengaluru, India']
REPORT='Battery_RUL_IEEE_Report.docx'
SLIDES='Battery_RUL_Pilot_Presentation.pptx'

def locate(root, folder, name):
    for path in (root/folder/name, root/name):
        if path.is_file(): return path
    raise FileNotFoundError(name)

def update(source, output):
    for folder in ('paper','slides'): (output/folder).mkdir(parents=True,exist_ok=True)
    d=Document(locate(source,'paper',REPORT))
    c=d.tables[0].cell(0,2)
    assert '[Supervisor Name]' in c.text or NAME in c.text, 'Unexpected author block'
    c.paragraphs[0].runs[0].text=NAME
    p=c.paragraphs[1]; p.runs[0].text='\n'.join(DETAILS)
    p.runs[0].font.size=Pt(9)
    d.save(output/'paper'/REPORT)
    r=Presentation(locate(source,'slides',SLIDES)); s=r.slides[0]
    box=next(x for x in s.shapes if x.has_text_frame and 'K Gagan Krishna' in x.text and 'Supervisor:' in x.text)
    footer=next(x for x in s.shapes if x.has_text_frame and x.text.startswith('Amrita Vishwa Vidyapeetham'))
    box.top=Inches(4.65); box.height=Inches(2.32)
    tf=box.text_frame; tf.clear(); tf.auto_size=MSO_AUTO_SIZE.NONE
    lines=[('K Gagan Krishna  •  K Ram Sathvik',20,True),('Supervisor: '+NAME,19,False),('Assistant Professor, Department of Mechanical Engineering',15,False),('Amrita School of Engineering',15,False),('Amrita Vishwa Vidyapeetham, Bengaluru, India',15,False)]
    for i,(txt,sz,bold) in enumerate(lines):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.space_after=PPTPt(4); p.space_before=PPTPt(0)
        rr=p.add_run(); rr.text=txt; rr.font.name='Aptos'; rr.font.size=PPTPt(sz); rr.font.bold=bold
        rr.font.color.rgb=RGBColor.from_string('FFFFFF' if i<2 else 'C9DDE5')
    footer._element.getparent().remove(footer._element)
    r.save(output/'slides'/SLIDES)

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--source',required=True,type=Path); a.add_argument('--output',required=True,type=Path)
    ns=a.parse_args(); update(ns.source,ns.output)
