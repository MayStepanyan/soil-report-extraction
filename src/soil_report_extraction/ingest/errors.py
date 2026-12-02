"""Ingest errors. Messages are safe to show to the person who uploaded the file."""


class IngestError(Exception):
    """Base class: the file was rejected before or during parsing."""


class FileTooLarge(IngestError):
    pass


class UnsupportedFileType(IngestError):
    pass


class CorruptFile(IngestError):
    pass


class ImageTooLarge(IngestError):
    pass


class ImageTooSmall(IngestError):
    pass


class TooManyPages(IngestError):
    pass


class EncryptedPdf(IngestError):
    pass
