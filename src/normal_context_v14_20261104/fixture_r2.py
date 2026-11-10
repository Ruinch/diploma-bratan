"""Separate inert R2 fixture. Passive strings, parameter binding, escaped text.

No source code import/execution, command launch, template evaluation, XML
parsing, external fetch, source URL resolution, or dynamic SQL occurs here.
"""
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sqlite3
from urllib.parse import parse_qs

ROUTES = ('/api/comments', '/api/notes', '/api/items')
JSON_KEYS = {'/api/comments': 'text', '/api/notes': 'content', '/api/items': 'message'}
LIMIT = 16384


def extract(path, body, content_type):
    if path not in ROUTES:
        raise ValueError('unknown route')
    if content_type == 'application/json':
        value = json.loads(body)
        if not isinstance(value, dict) or set(value) != {JSON_KEYS[path]}:
            raise ValueError('single ordinary text field required')
        text = value[JSON_KEYS[path]]
    elif content_type == 'application/x-www-form-urlencoded':
        value = parse_qs(body, keep_blank_values=True, strict_parsing=True, max_num_fields=2)
        if set(value) != {'message'} or len(value['message']) != 1:
            raise ValueError('single ordinary message field required')
        text = value['message'][0]
    elif content_type == 'text/plain':
        text = body
    else:
        raise ValueError('unsupported fixture media type')
    if not isinstance(text, str) or len(text.encode('utf-8')) > 8192 or '\x00' in text:
        raise ValueError('bounded UTF-8 text required')
    return text


def make_server(db):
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
                size = int(self.headers.get('Content-Length', '-1'))
                if self.path not in ROUTES or not 0 < size <= LIMIT:
                    raise ValueError('route/size')
                body = self.rfile.read(size).decode('utf-8')
                text = extract(self.path, body, self.headers.get_content_type())
                with sqlite3.connect(db) as con:
                    cursor = con.execute('INSERT INTO records(route,content) VALUES (?,?)', (self.path, text))
                    identifier = cursor.lastrowid
                self.reply(201, {'id': identifier, 'stored_characters': len(text)})
            except (ValueError, UnicodeError, TypeError):
                self.reply(400, {'error': 'invalid_fixture_request'})

        def do_GET(self):
            route, separator, identifier = self.path.rpartition('/')
            if route not in ROUTES or not separator or not identifier.isdigit():
                return self.reply(404, {'error': 'not_found'})
            with sqlite3.connect(db) as con:
                row = con.execute('SELECT route,content FROM records WHERE id=?', (int(identifier),)).fetchone()
            if row is None:
                return self.reply(404, {'error': 'not_found'})
            self.reply(200, {'id': int(identifier), 'route': row[0], 'content': row[1],
                'escaped_pre_html': '<pre>' + html.escape(row[1], quote=True) + '</pre>'})

    return ThreadingHTTPServer(('127.0.0.1', 0), Handler)
