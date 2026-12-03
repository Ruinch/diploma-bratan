# Inert HTTP classification example

[request_normal.json](request_normal.json) is the artificial input used by the
stable CLI. It contains exactly `method`, `url` and `body`, all strings. It is
neither a training observation nor a closed test, and it is never sent over HTTP.
