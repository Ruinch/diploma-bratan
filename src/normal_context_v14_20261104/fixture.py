"""Inert private fixture: parameterized text storage and escaped readback only.

Code/documentation is data. No eval/exec/shell/templates, XML parser, network
fetch, URL resolver, imported source files or subprocess APIs exist here.
"""
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sqlite3
from urllib.parse import parse_qs, urlsplit

ROUTES = ('/api/notes', '/api/snippets', '/api/revisions')
LIMIT = 16384


def extract(path, body, content_type):
    if path == '/api/notes':
        if content_type != 'application/json':
            raise ValueError('JSON required')
        value = json.loads(body)
        if set(value) != {'title', 'content'} or not isinstance(value['title'], str):
            raise ValueError('note schema')
        text = value['content']
    elif path == '/api/snippets':
        if content_type != 'application/json':
            raise ValueError('JSON required')
        value = json.loads(body)
        if set(value) != {'filename', 'source'} or not isinstance(value['filename'], str):
            raise ValueError('snippet schema')
        text = value['source']
    elif path == '/api/revisions':
        if content_type != 'application/x-www-form-urlencoded':
            raise ValueError('form required')
        value = parse_qs(body, keep_blank_values=True, strict_parsing=True, max_num_fields=4)
        if set(value) != {'summary', 'value'} or any(len(v) != 1 for v in value.values()):
            raise ValueError('revision schema')
        text = value['value'][0]
    else:
        raise ValueError('unknown route')
    if not isinstance(text, str) or len(text.encode('utf-8')) > 8192 or '\x00' in text:
        raise ValueError('bounded UTF-8 text required')
    return text


def make_server(db, port=0):
    with sqlite3.connect(db) as con:
        con.execute('CREATE TABLE records (id INTEGER PRIMARY KEY, route TEXT NOT NULL, content TEXT NOT NULL)')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, value):
            raw = json.dumps(value, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            try:
                n = int(self.headers.get('Content-Length', '-1'))
                if self.path not in ROUTES or not 0 < n <= LIMIT:
                    raise ValueError('route/size')
                raw = self.rfile.read(n)
                text = extract(self.path, raw.decode('utf-8'), self.headers.get_content_type())
                with sqlite3.connect(db) as con:
                    # These SQL statements are fixed; documentation is a bound value.
                    cursor = con.execute('INSERT INTO records(route,content) VALUES (?,?)', (self.path, text))
                    identifier = cursor.lastrowid
                self.reply(201, {'id': identifier, 'stored_characters': len(text)})
            except (ValueError, UnicodeError, TypeError):
                self.reply(400, {'error': 'invalid_fixture_request'})

        def do_GET(self):
            parsed = urlsplit(self.path)
            if not parsed.path.startswith('/records/') or not parsed.path.removeprefix('/records/').isdigit():
                return self.reply(404, {'error': 'not_found'})
            identifier = int(parsed.path.removeprefix('/records/'))
            with sqlite3.connect(db) as con:
                row = con.execute('SELECT route,content FROM records WHERE id=?', (identifier,)).fetchone()
            if row is None:
                return self.reply(404, {'error': 'not_found'})
            # This HTML is returned inside JSON, not interpreted as a page. It also
            # demonstrates a bounded escaped pre/text representation explicitly.
            self.reply(200, {'id': identifier, 'route': row[0], 'content': row[1],
                             'escaped_pre_html': '<pre>' + html.escape(row[1], quote=True) + '</pre>'})
    return ThreadingHTTPServer(('127.0.0.1', port), Handler)
