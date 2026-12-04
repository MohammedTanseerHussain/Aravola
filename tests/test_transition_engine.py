import pytest
from PIL import Image
from videomerger.transition_engine import NAMES, blend, transition_duration

@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('size',[(160,90),(90,160),(1,1)])
def test_frames(name,size):
    a=Image.new('RGB',size,'red'); b=Image.new('RGB',size,'blue')
    for p in (0,.1,.5,.9,1):
        out=blend(a,b,name,p)
        assert out.size==size and out.mode=='RGB'
    assert blend(a,b,name,1).tobytes()==b.tobytes()
    if name!='Hard Cut': assert blend(a,b,name,0).tobytes()==a.tobytes()

def test_duration():
    assert transition_duration('Crossfade',.75,.4)==.2
    assert transition_duration('Hard Cut',.75,2)==0
    assert transition_duration('Crossfade',.75,2,1)==0
