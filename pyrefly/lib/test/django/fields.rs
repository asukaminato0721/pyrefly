/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::django_testcase;
use crate::test::django::util::django_env;
use crate::testcase;

django_testcase!(
    test_union_field_instance_contract,
    r#"
from typing import Protocol, assert_type
from django.db import models

def flag() -> bool: ...

class HasName(Protocol):
    name: str

class Record(models.Model):
    name = models.CharField[str, str](max_length=20) if flag() else models.TextField[str, str]()
    different = models.CharField[str, str](max_length=20) if flag() else models.IntegerField[int, int]()

class ActiveBase(models.Model):
    is_active: bool | models.BooleanField[bool, bool]

class ActiveChild(ActiveBase):
    is_active = models.BooleanField()

def update(record: Record) -> None:
    assert_type(record.name, str)
    record.name = "hello"
    record.name = object()  # E: not assignable to attribute `name`
    assert_type(record.different, str | int)
    record.different = "hello"  # E: not assignable to attribute `different`
    record.different = 1  # E: not assignable to attribute `different`

value: HasName = Record()
"#,
);

django_testcase!(
    bug = "Override checks use the getter instead of the inferred setter",
    test_field_inferred_setter_override_contract,
    r#"
from django.db import models

class WideSetter(models.Model):
    name: models.CharField[str | int, str] = models.CharField(max_length=200)

class Child(WideSetter):
    name = models.CharField(max_length=100)  # E: inconsistent
"#,
);

testcase!(
    test_field_instance_contract_compatibility,
    django_env().enable_missing_override_decorator_error(),
    r#"
from typing import Protocol
from django.db import models

class HasName(Protocol):
    name: str

class ReadOnlyName(Protocol):
    @property
    def name(self) -> str: ...

class AnyName(Protocol):
    name: object

class Base(models.Model):
    name = models.TextField()
    class Meta:
        abstract = True

class Contact(Base):
    name = models.CharField(max_length=200)

def accept_name(value: HasName) -> None: ...
def accept_read_only_name(value: ReadOnlyName) -> None: ...

accept_name(Contact())
accept_read_only_name(Contact())
accept_name(Base())
accept_any_name: AnyName = Contact()  # E: not assignable

class WrongOverride(Base):
    name = models.IntegerField()  # E: inconsistent

class WrongName(models.Model):
    name = models.IntegerField()

accept_name(WrongName())  # E: not assignable

class PlainBase(models.Model):
    name: str

class FieldChild(PlainBase):
    name = models.CharField(max_length=200)

class FieldBase(models.Model):
    name: models.CharField[str, str] = models.CharField(max_length=200)

class PlainChild(FieldBase):
    name: str = "Alice"

class WideSetter(models.Model):
    name: models.CharField[str | int, str] = models.CharField(max_length=200)

class NarrowSetter(WideSetter):
    name: models.CharField[str, str] = models.CharField(max_length=200)  # E: inconsistent
"#,
);

django_testcase!(
    test_field_explicit_type_arguments,
    r#"
from typing import Any, Literal, assert_type
from django.db import models
from django.db.models.fields import _FieldDescriptor

class Contact(models.Model):
    name: models.CharField[str, str] = models.CharField(max_length=200)
    code = models.CharField[str, str](max_length=20)
    permissive: models.CharField[Any, str] = models.CharField(max_length=200)
    literal = models.CharField[str, Literal["fixed"]](max_length=20)
    loose: models.IntegerField[Any, Any] = models.IntegerField()

def update(contact: Contact) -> None:
    contact.name = "Alice"
    contact.name = 123  # E: not assignable
    contact.code = 123  # E: not assignable
    contact.permissive = 123

assert_type(Contact().name, str)
assert_type(Contact.name, _FieldDescriptor[models.CharField[str, str]])
assert_type(Contact.code, _FieldDescriptor[models.CharField[str, str]])
assert_type(Contact.permissive, _FieldDescriptor[models.CharField[Any, str]])
assert_type(Contact().literal, Literal["fixed"])
assert_type(Contact().loose, Any)
"#,
);

// `SerialField` is declared like django-stubs 6.1.3's `AutoField`: renamed type parameters
// alongside `_pyi_private_get_type`. Explicit arguments must still set its types.
django_testcase!(
    test_field_explicit_type_arguments_renamed_parameters,
    r#"
from typing import TypeVar, assert_type

from django.db import models
from django.db.models.fields import _FieldDescriptor

_ST_Serial_contra = TypeVar("_ST_Serial_contra", contravariant=True, default=int | str | None)
_GT_Serial_co = TypeVar("_GT_Serial_co", covariant=True, default=int)

class SerialField(models.Field[_ST_Serial_contra, _GT_Serial_co]):
    _pyi_private_set_type: int | str | None
    _pyi_private_get_type: int

class Ticket(models.Model):
    annotated: SerialField[bytes, bytes] = SerialField()
    constructed = SerialField[bytes, bytes]()

def update(ticket: Ticket) -> None:
    ticket.annotated = b"1"
    ticket.annotated = 1  # E: not assignable
    ticket.constructed = b"1"
    ticket.constructed = 1  # E: not assignable

assert_type(Ticket().annotated, bytes)
assert_type(Ticket().constructed, bytes)
assert_type(Ticket.constructed, _FieldDescriptor[SerialField[bytes, bytes]])
"#,
);

// Since django-stubs 6.1.3, most fields declare their types only as `Field` type arguments, with
// defaults, and no longer declare `_pyi_private_get_type`.
django_testcase!(
    test_field_types_from_field_base_defaults,
    r#"
from typing import TypeVar, assert_type

from django.db import models

_ST_Title_contra = TypeVar("_ST_Title_contra", contravariant=True, default=str | int)
_GT_Title_co = TypeVar("_GT_Title_co", covariant=True, default=str)

class TitleField(models.Field[_ST_Title_contra, _GT_Title_co]): ...

class Book(models.Model):
    title = TitleField()
    subtitle = TitleField(null=True)

def update(book: Book) -> None:
    book.subtitle = None
    book.title = None  # E: not assignable

assert_type(Book().title, str)
assert_type(Book().subtitle, str | None)
assert_type(Book.objects.aggregate(latest=models.Max("subtitle"))["latest"], str | None)
"#,
);

// https://github.com/pyrefly-org/pyrefly/issues/5975
django_testcase!(
    test_non_generic_field_subclass_null,
    r#"
from typing import TypeVar, assert_type

from django.db import models

_ST_Title_contra = TypeVar("_ST_Title_contra", contravariant=True, default=str | int)
_GT_Title_co = TypeVar("_GT_Title_co", covariant=True, default=str)

class TitleField(models.Field[_ST_Title_contra, _GT_Title_co]): ...

class TruncatingTitleField(TitleField):
    pass

class Transaction(models.Model):
    plain = TitleField(null=True)
    custom = TruncatingTitleField(null=True)

def update(transaction: Transaction) -> None:
    transaction.custom = None

assert_type(Transaction().plain, str | None)
assert_type(Transaction().custom, str | None)
assert_type(Transaction.plain.field.value_from_object(Transaction()), str | None)
assert_type(Transaction.custom.field.value_from_object(Transaction()), str | None)
"#,
);

// https://github.com/pyrefly-org/pyrefly/issues/5907
// A file field reads as a file object on an instance, even when `null=True` and the database
// holds `NULL`, while queries see the stored path. django-stubs 6.1.3 declares the first in
// `__get__` and the second as `_GT`.
django_testcase!(
    test_field_instance_read_from_descriptor,
    r#"
from typing import Any, Self, TypeVar, assert_type, overload

from django.db import models

_ST_File_contra = TypeVar("_ST_File_contra", contravariant=True, default=str | None)
_GT_File_co = TypeVar("_GT_File_co", covariant=True, default=str)

class StoredFile: ...

class AttachmentField(models.Field[_ST_File_contra, _GT_File_co]):
    @overload
    def __get__(self, instance: None, owner: Any) -> Self: ...  # E: inconsistent manner
    @overload
    def __get__(self, instance: models.Model, owner: Any) -> StoredFile: ...
    @overload
    def __get__(self, instance: Any, owner: Any) -> Self: ...
    def __get__(self, instance: Any, owner: Any) -> Any:
        raise NotImplementedError

class Doc(models.Model):
    pdf = AttachmentField()
    optional_pdf = AttachmentField(null=True)

assert_type(Doc().pdf, StoredFile)
assert_type(Doc().optional_pdf, StoredFile)
assert_type(Doc.objects.aggregate(latest=models.Max("optional_pdf"))["latest"], str | None)
"#,
);

django_testcase!(
    bug = "Field defaults overwrite type arguments inferred by the constructor",
    test_field_constructor_solved_type_arguments,
    r#"
from collections.abc import Sequence
from typing import Any, TypeVar, assert_type
from django.db import models

Value = TypeVar("Value", default=str)

class ConvertedField(models.Field[Value, Value]):
    def __init__(self, convert: type[Value]) -> None:
        super().__init__()

# The ArrayField overload in django-stubs 6.1.3+ infers its own arguments
# from its base field, rather than taking them directly as parameters.
Set = TypeVar("Set", contravariant=True, default=Sequence[Any])
Get = TypeVar("Get", covariant=True, default=list[Any])
ElemSet = TypeVar("ElemSet")
ElemGet = TypeVar("ElemGet")

class ArrayField(models.Field[Set, Get]):
    def __init__(self: "ArrayField[Sequence[ElemSet], list[ElemGet]]", base_field: models.Field[ElemSet, ElemGet]) -> None:
        ...

class Record(models.Model):
    amount = ConvertedField(int)
    scores = ArrayField(models.IntegerField[int, int]())
    nested_scores = ArrayField(ArrayField(models.IntegerField[int, int]()))

assert_type(Record().amount, str)
assert_type(Record().scores, list[Any])
assert_type(Record().nested_scores, list[Any])

def update(record: Record) -> None:
    record.amount = 1  # E: not assignable
    record.scores = [object()]
"#,
);

django_testcase!(
    bug = "An unrelated field type parameter suppresses nullability",
    test_nullable_field_with_unrelated_type_parameter,
    r#"
from typing import assert_type
from django.db import models

class TaggedField[Tag](models.CharField[str, str]): ...

class Record(models.Model):
    label = TaggedField[int](max_length=40, null=True)

assert_type(Record().label, str)

def update(record: Record) -> None:
    record.label = None  # E: not assignable
"#,
);

// django-stubs 6.1.4 uses a self-typed overload to distinguish non-null stored names.
// Keep the test's newer file stubs isolated from tests that cover the legacy declarations.
testcase!(
    bug = "File field specialization confuses stored names with wrapped reads",
    test_file_field_stored_name_and_instance_read,
    {
        let mut env = django_env();
        env.add_with_path(
            "django.db.models.fields.files",
            "django/db/models/fields/files.pyi",
            r#"
from typing import Any, Generic, Self, TypeVar, overload
from django.db.models.base import Model
from django.db.models.fields import Field

Name = TypeVar("Name", covariant=True, default=str | None)
Set = TypeVar("Set", contravariant=True, default=str | None)
Get = TypeVar("Get", covariant=True, default=str)

class FieldFile(Generic[Name]):
    @property
    def name(self) -> Name: ...

class FileDescriptor: ...

class FileField(Field[Set, Get]):
    def __init__(self, *, null: bool = False) -> None: ...
    @overload
    def __get__(self, instance: None, owner: Any) -> FileDescriptor: ...  # E: inconsistent manner
    @overload
    def __get__(self: FileField[Any, str], instance: Model, owner: Any) -> FieldFile[str]: ...
    @overload
    def __get__(self, instance: Model, owner: Any) -> FieldFile: ...
    @overload
    def __get__(self, instance: Any, owner: Any) -> Self: ...

class ImageField(FileField[Set, Get]): ...
"#,
        );
        env
    },
    r#"
from typing import Literal, assert_type
from django.db import models
from django.db.models.fields.files import FieldFile, FileField

class Document(models.Model):
    inferred = FileField()
    annotated: FileField[str, str] = FileField()
    nullable = FileField(null=True)

# The inferred field should have a non-null name, like the annotated field.
assert_type(Document().inferred.name, str | None)
assert_type(Document().annotated.name, str)
assert_type(Document().nullable.name, str | None)
assert_type(Document.objects.aggregate(name=models.Max("nullable"))["name"], str | None)

def update(document: Document) -> None:
    document.annotated = "report.pdf"
    # Assignment should not change the wrapper into the stored name.
    assert_type(document.annotated, Literal["report.pdf"])
"#,
);

django_testcase!(
    test_field_access_on_class_and_instance,
    r#"
from typing import assert_type

from django.db import models
from django.db.models.expressions import Combinable
from django.db.models.fields import _FieldDescriptor

class Contact(models.Model):
    address = models.CharField(max_length=200)

contact = Contact(address="123 Fake St")
assert_type(contact.address, str)
assert_type(
    Contact.address,
    _FieldDescriptor[models.CharField[str | int | Combinable, str]],
)
assert_type(Contact.address.field.max_length, int | None)
"#,
);

django_testcase!(
    test_file_field_access,
    r#"
from typing import assert_type
from django.db import models
from django.db.models.fields.files import FieldFile, FileDescriptor, ImageFieldFile

class CustomFieldFile(FieldFile):
    pass

class CustomFileField(models.FileField):
    attr_class = CustomFieldFile

class TypedFileField[_GT](models.FileField):
    pass

class Document(models.Model):
    pdf = models.FileField(null=True)
    image = models.ImageField(null=True)
    attachment = models.FileField()
    thumbnail = models.ImageField()
    custom = CustomFileField(null=True)
    typed = TypedFileField[CustomFieldFile](null=True)
    pages = models.IntegerField(null=True)

def update(document: Document) -> None:
    assert_type(Document.pdf, FileDescriptor)
    assert_type(document.pdf, FieldFile)
    assert_type(document.pdf.path, str)
    assert_type(document.image, ImageFieldFile)
    assert_type(document.attachment, FieldFile)
    assert_type(document.thumbnail, ImageFieldFile)
    assert_type(document.custom, CustomFieldFile)
    # `TypedFileField` does not pass its `_GT` to `Field`, so it is not the read type.
    assert_type(document.typed, FieldFile)
    assert_type(document.pages, int | None)

    document.pdf = None
    assert_type(document.pdf, FieldFile)
    document.pdf = "document.pdf"
    assert_type(document.pdf, FieldFile)
"#,
);

// https://github.com/pyrefly-org/pyrefly/issues/5322
django_testcase!(
    test_field_expression_assignment,
    r#"
from typing import assert_type
from django.db import models
from django.db.models import F, Value

class Book(models.Model):
    is_draft = models.BooleanField()
    pages = models.IntegerField()
    title = models.CharField(max_length=100)
    optional_pages = models.IntegerField(null=True)
    ordinary: bool = False

def update(book: Book) -> None:
    book.is_draft = F("other")
    assert_type(book.is_draft, bool)
    book.is_draft = Value(True)
    assert_type(book.is_draft, bool)
    book.pages = F("pages") + 1
    assert_type(book.pages, int)
    book.title = Value("New title")
    assert_type(book.title, str)
    book.optional_pages = F("pages")
    assert_type(book.optional_pages, int | None)
    book.optional_pages = None
    book.is_draft = "invalid"  # E: is not assignable to attribute `is_draft`
    book.is_draft = None  # E: is not assignable to attribute `is_draft`
    book.ordinary = F("other")  # E: is not assignable to attribute `ordinary`

class SpecialBook(Book):
    pass

def update_subclass(book: SpecialBook) -> None:
    book.is_draft = F("other")
    assert_type(book.is_draft, bool)
"#,
);

django_testcase!(
    test_field_assignment_narrowing,
    r#"
from typing import assert_type
from django.db import models
from django.db.models import F

class Author(models.Model):
    name = models.CharField(max_length=100)

class Book(models.Model):
    pages = models.IntegerField(null=True)
    title = models.CharField(max_length=100, null=True)
    author = models.ForeignKey(Author, on_delete=models.CASCADE, null=True)

    def set_pages(self, pages: int) -> int:
        self.pages = pages
        return self.pages + 1

def update(book: Book, pages: int, title: str, author: Author) -> None:
    book.pages = pages
    assert_type(book.pages, int)
    book.title = title
    assert_type(book.title, str)
    book.author = author
    assert_type(book.author, Author)
    book.author.name.upper()
    book.pages = F("pages") + 1
    assert_type(book.pages, int | None)
    book.pages = "123"
    assert_type(book.pages, int | None)
    book.pages = None
    assert_type(book.pages, None)

def defaults(book: Book) -> int:
    if book.pages is None:
        book.pages = 1
    if book.title is None:
        book.title = "Untitled"
    book.title.upper()
    return book.pages + 1

def update_generic[T: Book](book: T, pages: int) -> int:
    book.pages = pages
    return book.pages + 1
"#,
);

django_testcase!(
    test_field_choices_assignment,
    r#"
from typing import Literal, assert_type
from django.db import models
from django.db.models import F, Value

class Card(models.Model):
    suit = models.CharField(max_length=1, choices=(("A", "A"), ("B", "B")))
    optional_suit = models.CharField(max_length=1, choices=(("A", "A"), ("B", "B")), null=True)

def update(card: Card, suit: Literal["A", "B"]) -> None:
    card.suit = suit
    assert_type(card.suit, Literal["A", "B"])
    card.suit = "INVALID"  # E: is not assignable to attribute `suit`
    card.suit = 1  # E: is not assignable to attribute `suit`
    card.optional_suit = "INVALID"  # E: is not assignable to attribute `optional_suit`
    card.optional_suit = None
    assert_type(card.optional_suit, None)
    card.suit = F("suit")
    assert_type(card.suit, Literal["A", "B"])
    card.suit = Value("A")
    assert_type(card.suit, Literal["A", "B"])
    card.optional_suit = F("suit")
    assert_type(card.optional_suit, Literal["A", "B"] | None)
"#,
);

django_testcase!(
    test_field_expression_assignment_receivers,
    r#"
from typing import assert_type
from django.db import models
from django.db.models import F, Value

class Counter(models.Model):
    count = models.IntegerField()
    optional_count = models.IntegerField(null=True)

    def bump(self) -> None:
        self.count = F("count") + 1
        assert_type(self.count, int)
        self.optional_count = Value(1)
        assert_type(self.optional_count, int | None)

    def bump_explicit(self: "Counter") -> None:
        self.count = F("count") + 1

class SpecialCounter(Counter):
    def bump(self) -> None:
        self.count = F("count") + 1
        assert_type(self.count, int)

def update[T: Counter](counter: T) -> None:
    counter.count = F("count") + 1
    assert_type(counter.count, int)
    counter.optional_count = Value(1)
    assert_type(counter.optional_count, int | None)
"#,
);

django_testcase!(
    test_inherited_field_explicit_annotation,
    r#"
from typing import Final
from django.db import models

class Counter(models.Model):
    count = models.IntegerField()

class AnnotatedCounter(Counter):
    def reset(self) -> None:
        self.count: int = "123"  # E: `Literal['123']` is not assignable to attribute `count` with type `int`

class FinalCounter(Counter):
    def __init__(self) -> None:
        self.count: Final[int] = 1  # E: `FinalCounter.count` is read-only, but `Counter.count` is read-write

    def reset(self) -> None:
        self.count = 2  # E: Cannot set field `count`

class PlainCounter(Counter):
    count: int

    def reset(self) -> None:
        self.count = "123"  # E: is not assignable to attribute `count` with type `int`
"#,
);

django_testcase!(
    test_field_override_compatibility,
    r#"
from django.db import models

class AbstractName(models.Model):
    name = models.CharField(max_length=100)

    class Meta:
        abstract = True

class EmailName(AbstractName):
    name = models.EmailField()

class TextName(AbstractName):
    name = models.TextField()

class AnnotatedName(AbstractName):
    name: str

class PropertyName(AbstractName):
    @property
    def name(self) -> str:
        return "name"

    @name.setter
    def name(self, value: str) -> None:
        pass

class BadName(AbstractName):
    name: int  # E: Class member `BadName.name` overrides parent class `AbstractName` in an inconsistent manner

class ExplicitSetter(models.Model):
    @property
    def count(self) -> int:
        return 1

    @count.setter
    def count(self, value: str) -> None:
        pass

class FieldSetter(ExplicitSetter):
    count = models.IntegerField()

class BytesSetter(models.Model):
    @property
    def count(self) -> int:
        return 1

    @count.setter
    def count(self, value: bytes) -> None:
        pass

class BadFieldSetter(BytesSetter):
    count = models.IntegerField()  # E: `BadFieldSetter.count` has type `Combinable | float | int | str`, which is not assignable from `(value: bytes) -> None`
"#,
);

django_testcase!(
    test_field_intersection_assignment,
    r#"
from typing import ClassVar, Final
from django.db import models
from django.db.models import F

class CharRecord(models.Model):
    value = models.CharField(max_length=100)

class TextRecord(models.Model):
    value = models.TextField()

class PlainRecord:
    value: str

class FinalRecord:
    value: Final[str] = "fixed"

class ClassRecord:
    value: ClassVar[str] = "shared"

def update_char(record: CharRecord) -> None:
    if isinstance(record, TextRecord):
        record.value = "text"
        record.value = F("value")
        record.value = 1  # E: is not assignable to attribute `value`
    if isinstance(record, PlainRecord):
        record.value = "text"
        record.value = F("value")  # E: is not assignable to attribute `value`
    if isinstance(record, FinalRecord):
        record.value = "text"  # E: Cannot set field `value`
    if isinstance(record, ClassRecord):
        record.value = "text"  # E: Cannot set field `value`

def update_text(record: TextRecord) -> None:
    if isinstance(record, CharRecord):
        record.value = F("value")
        record.value = 1  # E: is not assignable to attribute `value`

def update_final(record: FinalRecord) -> None:
    if isinstance(record, CharRecord):
        record.value = "text"  # E: Cannot set field `value`
"#,
);

django_testcase!(
    test_textfield_nullable,
    r#"
from django.db import models

class Group(models.Model):
    name = models.TextField()

class Customer(models.Model):
    name = models.TextField(null=True)

def test():
    c = Customer.objects.create()
    c.name = None
"#,
);

django_testcase!(
    test_get_foo_display,
    r#"
from typing import assert_type

from django.db import models

class Person(models.Model):
    SHIRT_SIZES = {
        "S": "Small",
        "M": "Medium",
        "L": "Large",
    }
    name = models.CharField(max_length=60)
    shirt_size = models.CharField(max_length=2, choices=SHIRT_SIZES)

p = Person(name="Fred Flintstone", shirt_size="L")
p.save()
assert_type(p.shirt_size, str) 
assert_type(p.get_shirt_size_display(), str)
"#,
);

django_testcase!(
    test_charfield_choices_inline_tuple,
    r#"
from typing import assert_type, Literal

from django.db import models

class Card(models.Model):
    suit = models.CharField(
        max_length=100,
        choices=(
            ("CLUBS", "Clubs"),
            ("SPADES", "Spades"),
            ("HEARTS", "Hearts"),
            ("DIAMONDS", "Diamonds"),
        ),
    )

card = Card(suit="CLUBS")
assert_type(card.suit, Literal["CLUBS", "SPADES", "HEARTS", "DIAMONDS"])
"#,
);

django_testcase!(
    test_int_field,
    r#"
from django.db import models
from typing import assert_type

class Default(models.Model):
    int_field = models.IntegerField(default=0)

total_sum_typed = Default.objects.aggregate(
        total=models.Sum("int_field", output_field=models.IntegerField())
)
assert_type(total_sum_typed["total"], int | None)
"#,
);

// Mapping a union of Django field types to their Python types rebuilds the union through the
// solver, so a literal is absorbed by the class the field maps to.
django_testcase!(
    test_field_union_absorbs_literal,
    r#"
from typing import reveal_type
from django.db import models

def flag() -> bool: ...

class M(models.Model):
    x = models.CharField(max_length=10) if flag() else "A"

def probe(m: M) -> None:
    reveal_type(m.x)  # E: revealed type: str
"#,
);

django_testcase!(
    test_queryset_as_manager_preserves_custom_methods,
    r#"
from django.db import models

class NotificationQuerySet(models.QuerySet["Notification"]):
    def resolved(self):
        return self.filter(resolved_at__isnull=False)

class Notification(models.Model):
    resolved_at = models.DateTimeField(null=True, blank=True)
    objects = NotificationQuerySet.as_manager()

Notification.objects.resolved()
Notification.objects.all().resolved()
"#,
);

django_testcase!(
    test_queryset_manager_type,
    r#"
from typing import assert_type
from django.db import models

class Q(models.QuerySet["M"]):
    def active(self) -> int:
        return 1

    def _private(self) -> int:
        return 1

    def excluded(self) -> int:
        return 1
    excluded.queryset_only = True  # type: ignore[missing-attribute]

    def _included(self) -> int:
        return 1
    _included.queryset_only = False  # type: ignore[missing-attribute]

    @property
    def label(self) -> str:
        return "label"

    @classmethod
    def class_method(cls) -> int:
        return 1

class M(models.Model):
    objects = Q.as_manager()

def accept_manager(manager: models.Manager[M]) -> None: ...

accept_manager(M.objects)
assert_type(M.objects, models.Manager[M])
accept_manager(M.objects.db_manager())
assert_type(M.objects.db_manager().active(), int)
assert_type(M.objects.get(), M)
assert_type(M.objects.create(), M)
assert_type(M.objects.get_queryset(), Q)
assert_type(M.objects.all(), Q)
assert_type(M.objects.filter().active(), int)
assert_type(M.objects.active(), int)
assert_type(M.objects._included(), int)
M.objects.delete()  # E: has no attribute `delete`
M.objects._private()  # E: has no attribute `_private`
M.objects.excluded()  # E: has no attribute `excluded`
M.objects.label  # E: has no attribute `label`
M.objects.class_method()  # E: has no attribute `class_method`
M.objects.all().delete()
iter(M.objects)  # E: No matching overload found
"#,
);

django_testcase!(
    test_queryset_manager_model_binding,
    r#"
from typing import Generic, TypeVar, assert_type
from django.db import models

T = TypeVar("T", bound=models.Model)

class Q(models.QuerySet[T], Generic[T]):
    def active(self) -> int:
        return 1

class BareQ(models.QuerySet):
    def active(self) -> int:
        return 1

class Base(models.Model):
    objects = Q.as_manager()
    records = BareQ.as_manager()

    class Meta:
        abstract = True

class Child(Base): ...

assert_type(Base.objects.get(), Base)
assert_type(Child.objects.get(), Child)
assert_type(Child.records.get(), Child)
assert_type(Child.objects.active(), int)
assert_type(Child.objects.all().get(), Child)
assert_type(Child.objects.get_queryset(), Q[Child])
assert_type(Child.objects.filter().get(), Child)
assert_type(Child.records.all().get(), Child)
assert_type(Child.records.all()[0], Child)

class FixedQ(models.QuerySet["FixedBase"]):
    def active(self) -> int:
        return 1

    def accept_base(self, other: "FixedBase") -> "FixedBase":
        return other

class FixedBase(models.Model):
    objects = FixedQ.as_manager()

    class Meta:
        abstract = True

class FixedChild(FixedBase): ...

assert_type(FixedChild.objects.get(), FixedChild)
assert_type(FixedChild.objects.all().get(), FixedChild)
assert_type(FixedChild.objects.all()[0], FixedChild)
for child in FixedChild.objects.all():
    assert_type(child, FixedChild)
assert_type(FixedChild.objects.accept_base(FixedBase()), FixedBase)

class Plain(models.Model):
    objects = models.QuerySet.as_manager()

assert_type(Plain.objects.get(), Plain)
assert_type(Plain.objects.all().get(), Plain)

R = TypeVar("R")

class RowQ(models.QuerySet[T, R], Generic[T, R]):
    def active(self) -> int:
        return 1

class RowModel(models.Model):
    objects = RowQ.as_manager()

assert_type(RowModel.objects.get(), RowModel)
assert_type(RowModel.objects.all().get(), RowModel)
"#,
);

django_testcase!(
    test_queryset_manager_overrides,
    r#"
from django.db import models

class Q1(models.QuerySet):
    def first_method(self) -> int:
        return 1

class Q2(models.QuerySet):
    def second_method(self) -> int:
        return 2

class Base(models.Model):
    records = Q1.as_manager()

class Child(Base):
    records = Q2.as_manager()

Child.records.second_method()

class Parent(models.Model):
    objects: int = 1  # E: overrides ClassVar of the same name in parent class `Model`

class Invalid(Parent):
    objects: str = "bad"  # E: overrides parent class `Parent` in an inconsistent manner

class Pretender:
    @classmethod
    def as_manager(cls) -> str:
        return "not a manager"

class Ordinary(models.Model):
    records = Pretender.as_manager()

Ordinary.records.upper()
"#,
);

django_testcase!(
    test_queryset_manager_composition,
    r#"
from collections.abc import Iterable
from typing import Any, Protocol, Self, assert_type
from django.db import models

class Other(models.Model): ...

class Q(models.QuerySet["M"]):
    def all(self, *, active: bool = False) -> Self:
        return self.filter(active=active)

    def others(self) -> models.QuerySet[Other]:
        return Other.objects.all()

    def names(self) -> models.QuerySet[Other, str]:
        return models.QuerySet[Other, str]()

class M(models.Model):
    objects = Q.as_manager()

assert_type(M.objects.all()[0], M)
for row in M.objects.all():
    assert_type(row, M)
assert_type(M.objects.all().values_list("id", flat=True).first(), Any | None)
assert_type(M.objects.annotate(extra=models.Value(1)).get().extra, int)
assert_type(M.objects.annotate(extra=models.Value(1)).filter()[0].extra, int)
assert_type(M.objects.others().get(), Other)
assert_type(M.objects.others().create(), Other)
assert_type(M.objects.others()[0], Other)
assert_type(M.objects.names().get(), str)
assert_type(M.objects.names().first(), str | None)
assert_type(M.objects.names().create(), Other)
M.objects.all(active=True)  # E: Unexpected keyword argument
M.objects.get_queryset().all(active=True)

def preserve[T](value: T) -> T:
    return value

assert_type(preserve(M.objects.all())[0], M)
def accept_iterable(rows: Iterable[M]) -> None: ...
accept_iterable(M.objects.all())

class HasOthers(Protocol):
    def others(self) -> models.QuerySet[Other]: ...

def accept_protocol(manager: HasOthers) -> None: ...
accept_protocol(M.objects)

def choose() -> bool: ...
rows = M.objects.all() if choose() else M.objects.filter()
assert_type(rows[0], M)
"#,
);

django_testcase!(
    test_queryset_manager_specialized_rows,
    r#"
from typing import Generic, TypeVar, assert_type
from django.db import models

T = TypeVar("T", bound=models.Model)

class Q(models.QuerySet[T, tuple[T, int]], Generic[T]): ...

class Base(models.Model):
    records = Q.as_manager()
    objects = models.QuerySet.as_manager()

    class Meta:
        abstract = True

class Child(Base): ...

assert_type(Base.records.get(), tuple[Base, int])
assert_type(Child.records.get(), tuple[Child, int])
assert_type(Child.records.all()[0], tuple[Child, int])
for row in Child.records.all():
    assert_type(row, tuple[Child, int])

def accept_rows(rows: models.QuerySet[Child, tuple[Child, int]]) -> None: ...
accept_rows(Child.records.all())
assert_type(Child.objects.all(), models.QuerySet[Child])
def accept_children(rows: models.QuerySet[Child]) -> None: ...
accept_children(Child.objects.all())

class FixedBase(models.Model): ...

class FixedChild(FixedBase):
    objects = models.QuerySet[FixedBase].as_manager()

assert_type(FixedChild.objects.all(), models.QuerySet[FixedChild])
"#,
);

django_testcase!(
    test_queryset_manager_classmethod_self,
    r#"
from typing import Self, assert_type
from django.db import models

class Q(models.QuerySet["Base"]): ...

class Base(models.Model):
    objects = Q.as_manager()

    @classmethod
    def direct(cls) -> Self:
        return cls.objects.get()

    @classmethod
    def filtered(cls) -> Self:
        return cls.objects.filter().get()

    @classmethod
    def all_rows(cls) -> Self:
        return cls.objects.all().get()

    @classmethod
    def queryset(cls) -> Self:
        return cls.objects.get_queryset().get()

class Child(Base): ...

assert_type(Child.direct(), Child)
assert_type(Child.filtered(), Child)
assert_type(Child.all_rows(), Child)
assert_type(Child.queryset(), Child)
"#,
);

django_testcase!(
    test_queryset_manager_annotated_interfaces,
    r#"
from typing import ClassVar, assert_type
from django.db import models
from django.db.models.manager import BaseManager

class SpecificManager(models.Manager["Base"]):
    def custom(self) -> int:
        return 1

class Q(models.QuerySet["Base"]):
    def active(self) -> int:
        return 1

class Base(models.Model):
    records: SpecificManager = SpecificManager()
    objects: ClassVar[models.Manager["Base"]] = models.Manager()
    entries: BaseManager["Base"] = models.Manager()

    class Meta:
        abstract = True

class Invalid(Base):
    records = Q.as_manager()  # E: not assignable to attribute `records` with type `SpecificManager`

assert_type(Invalid.records.custom(), int)
Invalid.records.active()  # E: has no attribute `active`

class Valid(Base):
    records = SpecificManager()
    objects = Q.as_manager()
    entries = Q.as_manager()

assert_type(Valid.records.custom(), int)
assert_type(Valid.objects.get(), Valid)
assert_type(Valid.objects.active(), int)
assert_type(Valid.entries.get(), Valid)
assert_type(Valid.entries.active(), int)
"#,
);

django_testcase!(
    test_queryset_manager_instance_assignment,
    r#"
from typing import ClassVar, assert_type
from django.db import models

class Q(models.QuerySet["Base"]): ...

class Base(models.Model):
    objects: ClassVar[models.Manager["Base"]] = Q.as_manager()

class Child(Base):
    def reset(self) -> None:
        self.objects = Q.as_manager()  # E: Cannot set field `objects`

class DefaultManager(models.Model):
    def reset(self) -> None:
        self.objects = Q.as_manager()  # E: Cannot set field `objects`

class Ordinary:
    records = Q.as_manager()

assert_type(Ordinary.records.get(), Base)
"#,
);

django_testcase!(
    test_queryset_manager_inferred_manager_replacements,
    r#"
from typing import assert_type
from django.db import models
from django.db.models.manager import BaseManager

class ModelBase(models.Model): ...

class SpecificManager(models.Manager["Base"]):
    def custom(self) -> int:
        return 1

class Q(models.QuerySet["Base"]): ...

class Base(ModelBase):
    records = SpecificManager()
    standard = models.Manager[ModelBase]()
    base_manager = BaseManager[ModelBase]()

class PlainManager(Base):
    records = models.Manager()

class GeneratedManager(Base):
    records = Q.as_manager()

assert_type(PlainManager.records.get(), PlainManager)
assert_type(GeneratedManager.records.get(), GeneratedManager)

class Valid(Base):
    records = SpecificManager()
    standard = Q.as_manager()
    base_manager = Q.as_manager()

assert_type(Valid.records.custom(), int)
assert_type(Valid.standard.get(), Valid)
assert_type(Valid.base_manager.get(), Valid)
"#,
);

django_testcase!(
    test_queryset_manager_inherited_qualifiers,
    r#"
from typing import ClassVar, Final, assert_type
from django.db import models

class Q(models.QuerySet["Base"]): ...

class Base(models.Model):
    objects: ClassVar[models.Manager["Base"]] = models.Manager()
    records: Final[models.Manager["Base"]] = models.Manager()

class Child(Base):
    objects = Q.as_manager()
    records = Q.as_manager()  # E: `records` is declared as final in parent class `Base`

assert_type(Child.objects.get(), Child)
assert_type(Child.records.get(), Child)
child = Child()
child.objects = Child.objects  # E: Cannot set field `objects`
Child.records = Child.records  # E: Cannot set field `records`

class GrandChild(Child):
    objects = Q.as_manager()
    records = Q.as_manager()  # E: `records` is declared as final in parent class `Child`

assert_type(GrandChild.objects.get(), GrandChild)
grandchild = GrandChild()
grandchild.objects = GrandChild.objects  # E: Cannot set field `objects`
"#,
);

django_testcase!(
    test_queryset_manager_annotated_inherited_qualifiers,
    r#"
from typing import Annotated, ClassVar, Final, assert_type
from django.db import models

class Q(models.QuerySet["Base"]):
    def active(self) -> int:
        return 1

class Base(models.Model):
    records: Annotated[models.Manager["Base"], "doc"] = models.Manager()
    objects: ClassVar[Annotated[models.Manager["Base"], "doc"]] = models.Manager()
    locked: Final[Annotated[models.Manager["Base"], "doc"]] = models.Manager()

class Child(Base):
    records = Q.as_manager()
    objects = Q.as_manager()
    locked = Q.as_manager()  # E: `locked` is declared as final in parent class `Base`

assert_type(Child.records.get(), Child)
assert_type(Child.records.active(), int)
assert_type(Child.objects.get(), Child)
assert_type(Child.locked.get(), Child)
child = Child()
child.objects = Child.objects  # E: Cannot set field `objects`
Child.locked = Child.locked  # E: Cannot set field `locked`

class GrandChild(Child):
    records = Q.as_manager()
    objects = Q.as_manager()
    locked = Q.as_manager()  # E: `locked` is declared as final in parent class `Child`

assert_type(GrandChild.records.get(), GrandChild)
assert_type(GrandChild.objects.get(), GrandChild)
grandchild = GrandChild()
grandchild.objects = GrandChild.objects  # E: Cannot set field `objects`
"#,
);

// `Field` in django-stubs 6.1.3 defaults its type parameters to `Any`. A field that passes no
// arguments to it and declares its types the older way must keep them.
django_testcase!(
    test_field_private_types_under_defaulted_field_base,
    r#"
from datetime import timedelta
from typing import Any, Generic, TypeVar, assert_type

from django.db import models

_ST = TypeVar("_ST", contravariant=True, default=Any)
_GT = TypeVar("_GT", covariant=True, default=Any)

class DefaultedField(models.Field[_ST, _GT], Generic[_ST, _GT]): ...

class DurationField(DefaultedField):
    _pyi_private_get_type: timedelta
    _pyi_private_set_type: timedelta

class Record(models.Model):
    duration = DurationField()

record = Record()
assert_type(record.duration, timedelta)
record.duration = "nope"  # E: `Literal['nope']` is not assignable to attribute `duration`
"#,
);

django_testcase!(
    bug = "The field default overrides a constructor solution of Any",
    test_field_constructor_solved_any,
    r#"
from typing import Any, TypeVar, assert_type
from django.db import models

Value = TypeVar("Value", default=str)

class ConvertedField(models.Field[Value, Value]):
    def __init__(self, convert: type[Value]) -> None:
        super().__init__()

def dynamic_type() -> Any:
    return int

assert_type(ConvertedField(dynamic_type()), ConvertedField[Any])

class Record(models.Model):
    value = ConvertedField(dynamic_type())

assert_type(Record().value, str)

def update(record: Record) -> None:
    record.value = 1  # E: not assignable
"#,
);
