"""Shared, deterministic RGB transition renderer; no GUI or ML dependencies."""
import math
import numpy as np
from PIL import Image, ImageFilter, ImageDraw

GROUPS = {
    'Basic': ('Crossfade','Dip to Black','Hard Cut','Slide Left','Slide Up','Zoom In Fade','Bright Flash','Pull and Snap'),
    'Professional': ('Smooth Push','Blur Dissolve','Diagonal Wipe','Dip to White','Curtain Reveal','Vertical Push','Soft Focus','Center Reveal'),
    'Projects': ('Before & After Reveal','Grid Reveal','3D Card Flip','Zoom Through','Split Screen','Mosaic Reveal','Perspective Slide','Gallery Swipe'),
}
NAMES = tuple(n for group in GROUPS.values() for n in group)

def transition_duration(name, requested, incoming_duration, gap=0):
    if name.lower() == 'hard cut' or gap > 0.001:
        return 0.0
    return max(0., min(float(requested), float(incoming_duration)*0.5))

def sample_time(t, duration):
    return max(0., min(t, duration-0.001))

def blend(a, b, name, progress):
    a, b = a.convert('RGB'), b.convert('RGB')
    if a.size != b.size: b = b.resize(a.size)
    p = max(0., min(1., float(progress)))
    if name.lower() == 'hard cut' or p >= 1: return b
    if p <= 0: return a
    name = next((n for n in NAMES if n.lower()==name.lower()), 'Crossfade')
    q = p*p*(3-2*p)
    w,h = a.size
    def zoom(im, s):
        nw,nh=max(1,round(w*s)),max(1,round(h*s))
        out=Image.new('RGB',(w,h)); out.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),((w-nw)//2,(h-nh)//2)); return out
    if name in ('Dip to Black','Dip to White','Bright Flash'):
        color = 0 if name=='Dip to Black' else 255
        strength = 1-abs(2*q-1)
        if name=='Bright Flash': return Image.blend(Image.blend(a,b,q),Image.new('RGB',a.size,(255,255,255)),strength*.65)
        return Image.blend(a if q<.5 else b,Image.new('RGB',a.size,(color,)*3),strength)
    if name=='Gallery Swipe':
        out=a.copy(); out.paste(b,(w-round(w*q),0)); return out
    if name in ('Slide Left','Smooth Push','Slide Up','Vertical Push'):
        v=name in ('Slide Up','Vertical Push'); d=round((h if v else w)*(p if name.startswith('Slide') else q)); out=Image.new('RGB',a.size)
        out.paste(a,(0,-d) if v else (-d,0)); out.paste(b,(0,h-d) if v else (w-d,0)); return out
    if name in ('Blur Dissolve','Soft Focus'):
        r=math.sin(math.pi*p)*min(w,h)*(.035 if name=='Blur Dissolve' else .012)
        return Image.blend(a.filter(ImageFilter.GaussianBlur(r)),b.filter(ImageFilter.GaussianBlur(r)),q)
    if name in ('Zoom In Fade','Zoom Through','Pull and Snap'):
        if name=='Pull and Snap': return zoom(a,1-.28*q*2) if q<.5 else zoom(b,1+.32*(2-2*q))
        return Image.blend(zoom(a,1+q*(.65 if name=='Zoom Through' else .15)),zoom(b,1+(1-q)*.12),q)
    if name=='3D Card Flip':
        im=a if q<.5 else b; nw=max(1,round(w*abs(math.cos(math.pi*q)))); out=Image.new('RGB',a.size,(20,20,20)); out.paste(im.resize((nw,h),Image.Resampling.BILINEAR),((w-nw)//2,0)); return out
    if name=='Perspective Slide':
        out=a.copy(); nw=max(1,round(w*q)); nh=max(1,round(h*(.8+.2*q))); out.paste(b.resize((nw,nh),Image.Resampling.BILINEAR),(w-nw,(h-nh)//2)); return out
    mask=Image.new('L',a.size); d=ImageDraw.Draw(mask)
    if name=='Diagonal Wipe':
        edge=q*(w+h); d.polygon([(0,0),(edge,0),(edge-h,h),(0,h)],fill=255)
    elif name=='Curtain Reveal':
        x=round(w*q/2); d.rectangle((0,0,x,h),fill=255); d.rectangle((w-x,0,w,h),fill=255)
    elif name=='Center Reveal':
        r=math.hypot(w,h)*q/2; d.ellipse((w/2-r,h/2-r,w/2+r,h/2+r),fill=255)
    elif name in ('Grid Reveal','Mosaic Reveal'):
        cols,rows= (6,4) if name=='Grid Reveal' else (12,8)
        cols,rows=min(cols,w),min(rows,h)
        for j in range(rows):
            for i in range(cols):
                rank=(j*cols+i) if name=='Grid Reveal' else ((j*cols+i)*37)%(cols*rows)
                if (rank+.5)/(cols*rows)<=q: d.rectangle((i*w//cols,j*h//rows,(i+1)*w//cols-1,(j+1)*h//rows-1),fill=255)
    elif name=='Split Screen':
        d.rectangle((0,0,round(w*q),h//2),fill=255); d.rectangle((w-round(w*q),h//2,w,h),fill=255)
    elif name=='Before & After Reveal':
        x=round(w*q); d.rectangle((0,0,x,h),fill=255); out=Image.composite(b,a,mask); ImageDraw.Draw(out).line((x,0,x,h),fill=(235,235,235),width=max(1,w//320)); return out
    else: return Image.blend(a,b,p)
    return Image.composite(b,a,mask)

def moviepy_transition(previous, incoming, name, requested):
    """Apply incoming-head transition without changing timeline or audio."""
    start=float(incoming.start or 0); prev_start=float(previous.start or 0)
    duration=transition_duration(name,requested,incoming.duration,start-prev_start-previous.duration)
    if not duration: return incoming
    def frame(gf,t):
        if t>=duration: return gf(t)
        a=previous.get_frame(sample_time(start+t-prev_start,previous.duration))
        return np.asarray(blend(Image.fromarray(a),Image.fromarray(gf(t)),name,t/duration))
    return incoming.fl(frame)
