"""Draw original shop signs and pack fronts with browser Indic shaping."""

import base64
from pathlib import Path

from playwright.sync_api import sync_playwright

folder = Path(".cache/kirana-art")
folder.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    page = b.new_page()

    def paint(name, w, h, src):
        code = (
            """([w,h])=>{
        let a=document.createElement('canvas');a.width=w;a.height=h;const c=a.getContext('2d');
        function rect(x,y,w,h,f){c.fillStyle=f;c.fillRect(x,y,w,h)}
        function circle(x,y,r,f){c.fillStyle=f;c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fill()}
        function text(s,x,y,n,f){c.textAlign='center';c.textBaseline='middle';c.font='900 '+n+'px Arial, sans-serif';c.fillStyle=f;c.fillText(s,x,y)}
        const red='#ac1311',gold='#ffc834',cream='#fff5bf',green='#00543e',dark='#4a110e';
        """
            + src
            + """
        return a.toDataURL().split(',')[1]}"""
        )
        (folder / (name + ".png")).write_bytes(
            base64.b64decode(page.evaluate(code, [w, h]))
        )

    paint(
        "sign",
        3600,
        440,
        """
    rect(0,0,w,h,red);rect(10,10,w-20,h-20,gold);rect(21,21,w-42,h-42,red);
    for(let i=40;i<w;i+=32){circle(i,35,4,cream);circle(i,h-35,4,cream)}
    for(let x of [405,3195]){
      rect(x-333,58,666,324,cream);rect(x-325,66,650,308,green);
      text(x<500?'शुभ लाभ':'फिर आइए',x,180,115,gold);
      text(x<500?'DAL • ATTA • CHAI':'UPI ACCEPTED',x,300,55,cream)
    }
    text('नुक्कड़ किराना स्टोर',1809,204,228,dark);
    text('नुक्कड़ किराना स्टोर',1800,197,228,cream);
    text('★     N U K K A D     K I R A N A     •     G E N E R A L    S T O R E S     ★',1800,346,54,gold);
    """,
    )
    for j, (title, sub, col) in enumerate(
        [
            ("मसाला", "MASALA", "#b00c18"),
            ("आटा", "ATTA", "#db7b13"),
            ("चाय", "CHAI", "#15683b"),
            ("बेसन", "BESAN", "#eaac05"),
            ("नमकीन", "BHUJIA", "#e44313"),
            ("दूध", "MILK", "#105698"),
            ("दाल", "DAL", "#aa173e"),
            ("साबुन", "SOAP", "#0e9395"),
        ]
    ):
        paint(
            str(j),
            196,
            330,
            f"""const col='{col}';rect(0,0,w,h,col);rect(4,4,w-8,h-8,cream);rect(8,8,w-16,h-16,col);
        text('NUKKAD',98,40,30,cream);circle(98,137,81,cream);circle(98,137,76,gold);
        text('{title}',98,126,43,dark);text('{sub}',98,169,24,red);
        rect(8,230,180,39,cream);text('SPECIAL',98,251,27,green);text('★ ★ ★',98,291,23,cream)""",
        )
    b.close()
