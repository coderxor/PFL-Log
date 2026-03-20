from logparser.Drain import LogParser

input_dir = '../'
output_dir = './Drain_result/'

log_file = 'BGL.log'

log_format = '<Label> <Timestamp> <Date> <Node> <Time> <Component> <Level> <Content>'

regex = [
    r'core\.\d+',
    r'blk_-?\d+',
    r'node-\d+'
]

st = 0.5
depth = 4

parser = LogParser(
    log_format,
    indir=input_dir,
    outdir=output_dir,
    depth=depth,
    st=st,
    rex=regex
)

parser.parse(log_file)