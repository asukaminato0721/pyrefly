/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

use crate::django_testcase;
use crate::test::django::util::django_env;
use crate::test::util::TestEnv;
use crate::testcase;

// https://github.com/pyrefly-org/pyrefly/issues/5884
django_testcase!(
    test_model_keyword_validation_basic,
    r#"
from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)
    age = models.IntegerField()

def f() -> None:
    # Valid calls
    Author(name="Alice", age=30)
    Author(name="Alice")
    Author()
    Author.objects.create(name="Alice", age=30)
    Author.objects.update(name="Alice", age=30)
    Author.objects.get_or_create(name="Alice", defaults={"age": 30})
    Author.objects.update_or_create(name="Alice", defaults={"age": 30})

    # `nam` is not a field of `Author`.
    Author(nam="x")  # E: Unexpected keyword argument `nam` for model `Author`\n  Did you mean `name`?
    Author.objects.create(nam="x")  # E: Unexpected keyword argument `nam` for model `Author`
    Author.objects.update(nam="x")  # E: Unexpected keyword argument `nam` for model `Author`
    Author.objects.get_or_create(name="x", defaults={"nam": "y"})  # E: Unexpected field `nam` for model `Author`
    Author.objects.update_or_create(name="x", defaults={"nam": "y"})  # E: Unexpected field `nam` for model `Author`

    # A list is not a valid value for an `IntegerField`.
    Author(age=[])  # E: Argument `list[@_]` is not assignable to parameter `age` with type `Combinable | float | int | str`
    Author.objects.create(age=[])  # E: Argument `list[@_]` is not assignable to parameter `age` with type `Combinable | float | int | str`
    Author.objects.update(age=[])  # E: Argument `list[@_]` is not assignable to parameter `age` with type `Combinable | float | int | str`
    Author.objects.get_or_create(name="x", defaults={"age": []})  # E: Argument `list[@_]` is not assignable to parameter `age` with type `Combinable | float | int | str`
    Author.objects.update_or_create(name="x", defaults={"age": []})  # E: Argument `list[@_]` is not assignable to parameter `age` with type `Combinable | float | int | str`
"#,
);

django_testcase!(
    test_model_keyword_async_queryset_and_create_defaults,
    r#"
from django.db import models
from django.db.models import F, Value

class Author(models.Model):
    name = models.CharField(max_length=100)
    age = models.IntegerField()

async def f() -> None:
    await Author.objects.acreate(name="Alice", age=30)
    await Author.objects.acreate(nam="x")  # E: Unexpected keyword argument `nam` for model `Author`
    await Author.objects.acreate(age=[])  # E: Argument `list[@_]` is not assignable to parameter `age`

    await Author.objects.aupdate(age=F("age") + 1)
    await Author.objects.aupdate(nam="x")  # E: Unexpected keyword argument `nam` for model `Author`
    await Author.objects.aupdate(age=[])  # E: Argument `list[@_]` is not assignable to parameter `age`

    await Author.objects.aget_or_create(name="Alice", defaults={"nam": "x"})  # E: Unexpected field `nam` for model `Author`
    await Author.objects.aupdate_or_create(
        name="Alice",
        defaults={"age": 30},
        create_defaults={"nam": "x", "age": []},  # E: Unexpected field `nam` for model `Author`  # E: Argument `list[@_]` is not assignable to parameter `age`
    )

    # Positional defaults and create_defaults
    Author.objects.get_or_create({"nam": "x"}, name="Alice")  # E: Unexpected field `nam` for model `Author`
    Author.objects.update_or_create({"age": 1}, {"nam": "x"}, name="Alice")  # E: Unexpected field `nam` for model `Author`

    # QuerySet methods and annotations
    Author.objects.filter(age__gt=10).update(age=F("age") + 1)
    Author.objects.filter(age__gt=10).update(nam="x")  # E: Unexpected keyword argument `nam` for model `Author`
    Author.objects.all().create(age=[])  # E: Argument `list[@_]` is not assignable to parameter `age`
    Author.objects.annotate(extra=Value(1)).update(extra=2)  # E: Unexpected keyword argument `extra` for model `Author`
    Author.objects.annotate(extra=Value(1)).update(age=F("extra"))
"#,
);

django_testcase!(
    test_model_keyword_kwargs_and_defaults_edge_cases,
    r#"
from collections.abc import Callable
from typing import Any
from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)
    age = models.IntegerField()
    bio = models.CharField(max_length=100, null=True)

def needs_arg(x: int) -> int:
    return x

def optional_arg(x: int = 0) -> int:
    return x

def f(
    extra: dict[str, Any],
    dynamic_key: str,
    age_or_fn: int | Callable[[], int],
) -> None:
    # Unpacked **kwargs stay unchecked, while explicit keywords are still checked.
    Author(**extra)
    Author(name="Alice", **extra)
    Author(nam="x", **extra)  # E: Unexpected keyword argument `nam` for model `Author`
    Author.objects.create(**extra)
    Author.objects.update(**extra)

    # Non-literal defaults and dynamic keys stay unchecked.
    Author.objects.get_or_create(name="Alice", defaults=extra)
    Author.objects.get_or_create(name="Alice", defaults=None)
    Author.objects.get_or_create(name="Alice", defaults={dynamic_key: []})
    Author.objects.get_or_create(name="Alice", defaults={**extra, "age": 10})
    Author.objects.get_or_create(name="Alice", defaults={**extra, "nam": "x"})  # E: Unexpected field `nam` for model `Author`

    # Callables are invoked by Django in `defaults` and `create_defaults`.
    Author.objects.get_or_create(name="Alice", defaults={"age": lambda: 42})
    Author.objects.get_or_create(name="Alice", defaults={"age": optional_arg})
    Author.objects.get_or_create(name="Alice", defaults={"age": age_or_fn})
    Author.objects.get_or_create(name="Alice", defaults={"bio": lambda: None})
    Author.objects.get_or_create(name="Alice", defaults={"age": lambda: []})  # E: is not assignable to parameter `age`
    Author.objects.get_or_create(name="Alice", defaults={"age": needs_arg})  # E: is not assignable to parameter `age`
    Author.objects.get_or_create(name="Alice", defaults={"name": lambda: None})  # E: is not assignable to parameter `name`

    # Lookup kwargs in get_or_create / update_or_create are not restricted to direct field names.
    Author.objects.get_or_create(name__iexact="alice", defaults={"age": 10})
    Author.objects.update_or_create(name__iexact="alice", defaults={"age": 10})

    # Errors inside argument values are not duplicated.
    Author(age=unknown_var)  # E: Could not find name `unknown_var`
    Author.objects.get_or_create(name="Alice", defaults={"age": unknown_var2})  # E: Could not find name `unknown_var2`
"#,
);

django_testcase!(
    test_model_keyword_primary_keys,
    r#"
import uuid
from django.db import models

class DefaultPk(models.Model):
    name = models.CharField(max_length=100)

class UuidPk(models.Model):
    uuid = models.UUIDField(primary_key=True)
    name = models.CharField(max_length=100)

class FkPk(models.Model):
    parent = models.ForeignKey(DefaultPk, on_delete=models.CASCADE, primary_key=True)

def f(u: uuid.UUID) -> None:
    DefaultPk(id=1, name="a")
    DefaultPk(id=None, name="a")
    DefaultPk(pk=1, name="a")
    DefaultPk(pk=None, name="a")
    DefaultPk(id=[])  # E: Argument `list[@_]` is not assignable to parameter `id`
    DefaultPk(pk=[])  # E: Argument `list[@_]` is not assignable to parameter `pk`
    DefaultPk.objects.update(id=1)
    DefaultPk.objects.update(pk=1)
    DefaultPk.objects.update(id=[])  # E: Argument `list[@_]` is not assignable to parameter `id`

    UuidPk(uuid=u, name="a")
    UuidPk(uuid="550e8400-e29b-41d4-a716-446655440000")
    UuidPk(pk=u)
    UuidPk(pk="550e8400-e29b-41d4-a716-446655440000")
    UuidPk(uuid=123)  # E: Argument `Literal[123]` is not assignable to parameter `uuid`
    UuidPk(pk=123)  # E: Argument `Literal[123]` is not assignable to parameter `pk`
    UuidPk(id=1)  # E: Unexpected keyword argument `id` for model `UuidPk`
    UuidPk.objects.update(id=1)  # E: Unexpected keyword argument `id` for model `UuidPk`

    FkPk(parent=DefaultPk())
    FkPk(parent_id=1)
    FkPk(parent_id="1")
    FkPk(pk=1)
    FkPk(pk="1")
    FkPk(pk=[])  # E: Argument `list[@_]` is not assignable to parameter `pk`
    FkPk(id=1)  # E: Unexpected keyword argument `id` for model `FkPk`
"#,
);

django_testcase!(
    test_model_keyword_composite_pk_queryset_q_and_order,
    r#"
import uuid
from django.db import models
from django.db.models import F, Q

class Author(models.Model):
    name = models.CharField(max_length=100)
    age = models.IntegerField()
    is_active = models.BooleanField(default=True)

class UuidAuthor(models.Model):
    uuid = models.UUIDField(primary_key=True)

class UuidBook(models.Model):
    author = models.ForeignKey(UuidAuthor, on_delete=models.CASCADE)

class Slugged(models.Model):
    slug = models.CharField(max_length=50, unique=True)

class Coded(models.Model):
    code = models.UUIDField(unique=True)

class ToField(models.Model):
    s = models.ForeignKey(Slugged, on_delete=models.CASCADE, to_field="slug")
    c = models.ForeignKey(Coded, on_delete=models.CASCADE, to_field="code")

class Comp(models.Model):
    pk = models.CompositePrimaryKey("a", "b")
    a = models.IntegerField()
    b = models.IntegerField()

class Ordered(models.Model):
    author = models.ForeignKey(Author, on_delete=models.CASCADE)

    class Meta:
        order_with_respect_to = "author"

class OrderedChild(Ordered):
    pass

def f(u: uuid.UUID) -> None:
    # CompositePrimaryKey
    Comp(pk=(1, 2))
    Comp.objects.create(pk=(1, 2))
    Comp(a=1, b=2)
    Comp(a=[])  # E: Argument `list[@_]` is not assignable to parameter `a`
    Comp(id=1)  # E: Unexpected keyword argument `id` for model `Comp`

    # `_id` and update() use the related PK's setter type (including str for UUIDField).
    UuidBook(author_id=u)
    UuidBook.objects.create(author_id=str(u))
    UuidBook.objects.create(author_id=123)  # E: Argument `Literal[123]` is not assignable to parameter `author_id`
    UuidBook.objects.update(author=u)
    UuidBook.objects.update(author=str(u))
    UuidBook.objects.update(author=123)  # E: Argument `Literal[123]` is not assignable to parameter `author`

    # ForeignKey(..., to_field=...) uses the target field's setter type.
    ToField(s_id="x")
    ToField.objects.create(s_id="x")
    ToField.objects.create(s_id=[])  # E: Argument `list[@_]` is not assignable to parameter `s_id`
    ToField.objects.update(s="x")
    ToField.objects.update(s=[])  # E: Argument `list[@_]` is not assignable to parameter `s`
    ToField.objects.create(c_id=u)
    ToField.objects.create(c_id=str(u))
    ToField.objects.create(c_id=123)  # E: Argument `Literal[123]` is not assignable to parameter `c_id`
    ToField.objects.update(c=str(u))
    ToField.objects.update(c=123)  # E: Argument `Literal[123]` is not assignable to parameter `c`

    # update() accepts QuerySet and Q in addition to Combinable / BaseExpression
    Author.objects.update(age=Author.objects.values("age")[:1])
    Author.objects.update(age=Author.objects.values_list("age", flat=True)[:1])
    Author.objects.update(is_active=Q(age__gte=18))
    Author.objects.update(age=[])  # E: Argument `list[@_]` is not assignable to parameter `age`

    # _order is valid when Meta sets order_with_respect_to
    Ordered(_order=1)
    Ordered.objects.create(_order=1)
    Ordered.objects.update(_order=F("_order") + 1)
    OrderedChild(_order=2)
    Ordered(_order=[])  # E: Argument `list[@_]` is not assignable to parameter `_order`
    Author(_order=1)  # E: Unexpected keyword argument `_order` for model `Author`
"#,
);

django_testcase!(
    test_model_keyword_relations_and_managers,
    r#"
from django.contrib.contenttypes.fields import GenericForeignKey, GenericRelation
from django.contrib.contenttypes.models import ContentType
from django.db import models
from django.db.models import F

class Author(models.Model):
    name = models.CharField(max_length=100)

class Reader(models.Model):
    name = models.CharField(max_length=100)

class Book(models.Model):
    title = models.CharField(max_length=100)
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    editor = models.ForeignKey(Author, on_delete=models.CASCADE, null=True, related_name="edited_books")
    coauthors = models.ManyToManyField(Author, related_name="coauthored_books")

class Place(models.Model):
    name = models.CharField(max_length=50)

class Restaurant(models.Model):
    place = models.OneToOneField(Place, on_delete=models.CASCADE)

class TaggedItem(models.Model):
    content_type = models.ForeignKey(ContentType, on_delete=models.CASCADE)
    object_id = models.PositiveIntegerField()
    content_object = GenericForeignKey("content_type", "object_id")

class Article(models.Model):
    title = models.CharField(max_length=100)
    tags = GenericRelation(TaggedItem)

def f(author: Author, book: Book, reader: Reader, author_or_f: Author | F) -> None:
    # Forward FK and `_id`
    Book(title="Dune", author=author, editor=None)
    Book(title="Dune", author_id=1, editor_id=None)
    Book(author_id="1")
    Book(author=reader)  # E: Argument `Reader` is not assignable to parameter `author` with type `Author`
    Book(author=123)  # E: Argument `Literal[123]` is not assignable to parameter `author` with type `Author`
    Book(author=None)  # E: Argument `None` is not assignable to parameter `author` with type `Author`
    Book(author_id=[])  # E: Argument `list[@_]` is not assignable to parameter `author_id`
    Book(author_id=None)  # E: Argument `None` is not assignable to parameter `author_id`

    # SQL expressions and raw PKs in update() on FK and `_id`
    Book.objects.update(author=F("editor"))
    Book.objects.update(author=author_or_f)
    Book.objects.update(author_id=F("editor_id"))
    Book.objects.update(author=1)
    Book.objects.update(author="1")
    Book.objects.update(author=123)
    Book.objects.update(editor=None)
    Book.objects.update(author=reader)  # E: Argument `Reader` is not assignable to parameter `author`
    Book.objects.update(author=[])  # E: Argument `list[@_]` is not assignable to parameter `author`
    Book.objects.update(author=None)  # E: Argument `None` is not assignable to parameter `author`
    Book.objects.create(author=123)  # E: Argument `Literal[123]` is not assignable to parameter `author` with type `Author`

    # ManyToManyField and reverse relations cannot be assigned directly.
    Book(coauthors=[author])  # E: Unexpected keyword argument `coauthors` for model `Book`
    Book.objects.create(coauthors=[author])  # E: Unexpected keyword argument `coauthors` for model `Book`
    Book.objects.update(coauthors=[author])  # E: Unexpected keyword argument `coauthors` for model `Book`
    Author(book_set=[])  # E: Unexpected keyword argument `book_set` for model `Author`
    Author(edited_books=[])  # E: Unexpected keyword argument `edited_books` for model `Author`
    Place(restaurant=Restaurant())  # E: Unexpected keyword argument `restaurant` for model `Place`

    # RelatedManager and ManyRelatedManager
    author.book_set.create(title="Dune")
    author.book_set.create(titl="Dune")  # E: Unexpected keyword argument `titl` for model `Book`
    author.book_set.update(title=[])  # E: Argument `list[@_]` is not assignable to parameter `title`
    book.coauthors.create(name="Bob", through_defaults={"extra": 1})
    book.coauthors.create(nam="Bob")  # E: Unexpected keyword argument `nam` for model `Author`
    book.coauthors.update(name=[])  # E: Argument `list[@_]` is not assignable to parameter `name`
    book.coauthors.get_or_create(name="Bob", defaults={"nam": "x"}, through_defaults={"extra": 1})  # E: Unexpected field `nam` for model `Author`

    # GenericForeignKey is valid in __init__/create, invalid in update; GenericRelation is never valid.
    TaggedItem(content_object=book)
    TaggedItem.objects.create(content_object=book)
    TaggedItem.objects.update(content_object=book)  # E: Unexpected keyword argument `content_object` for model `TaggedItem`
    Article(tags=[])  # E: Unexpected keyword argument `tags` for model `Article`
"#,
);

django_testcase!(
    test_model_keyword_properties_choices_and_non_fields,
    r#"
from typing import TypedDict
from django.db import models

class ConfigDict(TypedDict):
    host: str

class Person(models.Model):
    SHIRT_SIZES = {"S": "Small", "L": "Large"}
    ordinary: bool = False

    first_name = models.CharField(max_length=50)
    strict_name: models.CharField[str, str] = models.CharField(max_length=50)
    suit = models.CharField(max_length=1, choices=(("A", "A"), ("B", "B")))
    config: models.Field[ConfigDict, ConfigDict] = models.Field()

    @property
    def full_name(self) -> str:
        return self.first_name

    @full_name.setter
    def full_name(self, value: str) -> None:
        self.first_name = value

    @property
    def readonly_name(self) -> str:
        return self.first_name

def f() -> None:
    # Writable property works in Model(...) / create() / defaults=, not in update().
    Person(full_name="Ada")
    Person.objects.create(full_name="Ada")
    Person.objects.get_or_create(first_name="Ada", defaults={"full_name": "Ada"})
    Person(full_name=123)  # E: Argument `Literal[123]` is not assignable to parameter `full_name` with type `str`
    Person.objects.update(full_name="Ada")  # E: Unexpected keyword argument `full_name` for model `Person`

    # Read-only property and non-field attributes are rejected.
    Person(readonly_name="Ada")  # E: Unexpected keyword argument `readonly_name` for model `Person`
    Person(ordinary=True)  # E: Unexpected keyword argument `ordinary` for model `Person`
    Person(SHIRT_SIZES={})  # E: Unexpected keyword argument `SHIRT_SIZES` for model `Person`
    Person(objects=Person.objects)  # E: Unexpected keyword argument `objects` for model `Person`
    Person(save=None)  # E: Unexpected keyword argument `save` for model `Person`
    Person(get_suit_display=None)  # E: Unexpected keyword argument `get_suit_display` for model `Person`

    # Explicit field type arguments and choices narrowing.
    Person(strict_name="Ada", suit="A")
    Person(strict_name=123)  # E: Argument `Literal[123]` is not assignable to parameter `strict_name` with type `str`
    Person(suit="INVALID")  # E: Argument `Literal['INVALID']` is not assignable to parameter `suit`
    Person.objects.update(suit="INVALID")  # E: Argument `Literal['INVALID']` is not assignable to parameter `suit`

    # Contextual typing for TypedDict field values.
    Person(config={"host": "localhost"})
    Person(config={"host": 123})  # E: is not assignable to parameter `config` with type `ConfigDict`
"#,
);

django_testcase!(
    test_model_keyword_inheritance_custom_managers_and_escapes,
    r#"
from typing import Any, TypeVar
from django.contrib.auth.models import Permission, User
from django.contrib.contenttypes.models import ContentType
from django.db import models

class AbstractBase(models.Model):
    base_name = models.CharField(max_length=100)

    class Meta:
        abstract = True

class PlainMixin:
    mixin_count = models.IntegerField()

class ConcreteParent(AbstractBase):
    parent_name = models.CharField(max_length=100)

class Child(PlainMixin, ConcreteParent):
    child_name = models.CharField(max_length=100)

class BookQuerySet(models.QuerySet["Book"]):
    def published(self) -> "BookQuerySet":
        return self

class BookManager(models.Manager):
    pass

class Book(models.Model):
    title = models.CharField(max_length=100)
    objects = BookQuerySet.as_manager()
    custom = BookManager()
    from_qs = models.Manager.from_queryset(BookQuerySet)()

class CustomInitModel(models.Model):
    name = models.CharField(max_length=100)

    def __init__(self, *args: Any, extra: int = 0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

class DynamicBaseModel(Any, models.Model):
    name = models.CharField(max_length=100)

class UntypedFieldModel(models.Model):
    name = models.CharField(max_length=100)
    dynamic: Any = None

class OverriddenManager(models.Manager["OverriddenModel"]):
    def create(self, custom_arg: int) -> "OverriddenModel":  # type: ignore[override]
        return OverriddenModel()

class OverriddenModel(models.Model):
    name = models.CharField(max_length=100)
    objects = OverriddenManager()

M = TypeVar("M", bound=models.Model)

def f(generic_qs: models.QuerySet[M], base_qs: models.QuerySet[models.Model]) -> None:
    # Inherited fields from abstract, concrete, and plain mixins + parent pointer.
    Child(base_name="a", parent_name="b", child_name="c", mixin_count=1)
    Child(concreteparent_ptr=ConcreteParent(), concreteparent_ptr_id=1)
    Child(concreteparent_ptr=123)  # E: Argument `Literal[123]` is not assignable to parameter `concreteparent_ptr` with type `ConcreteParent`
    Child(abstractbase_ptr=1)  # E: Unexpected keyword argument `abstractbase_ptr` for model `Child`
    Child(mixin_count=[])  # E: Argument `list[@_]` is not assignable to parameter `mixin_count`

    # Custom managers / as_manager / from_queryset.
    Book.objects.create(title="Dune")
    Book.objects.create(titl="Dune")  # E: Unexpected keyword argument `titl` for model `Book`
    Book.objects.published().update(titl="Dune")  # E: Unexpected keyword argument `titl` for model `Book`
    Book.custom.create(titl="Dune")  # E: Unexpected keyword argument `titl` for model `Book`
    Book.from_qs.create(titl="Dune")  # E: Unexpected keyword argument `titl` for model `Book`

    # Custom __init__ skips Model(...)/create() unknown-field check, but update() is still checked.
    CustomInitModel(extra=1, name="a")
    CustomInitModel.objects.create(extra=1, name="a")
    CustomInitModel.objects.update(extra=1)  # E: Unexpected keyword argument `extra` for model `CustomInitModel`

    # Model with Any base allows unknown kwargs, still type-checks known fields.
    DynamicBaseModel(unknown_from_base=1, name="a")
    DynamicBaseModel(name=[])  # E: Argument `list[@_]` is not assignable to parameter `name`

    # Untyped third-party field is accepted, unknown names are still rejected.
    UntypedFieldModel(name="a", dynamic=123)
    UntypedFieldModel(nam="a")  # E: Unexpected keyword argument `nam` for model `UntypedFieldModel`

    # Overridden Manager.create uses its own signature.
    OverriddenModel.objects.create(custom_arg=1)

    # Generic / bare Model stays unchecked.
    models.Model(anything=1)
    generic_qs.create(anything=1)
    generic_qs.update(anything=1)
    base_qs.create(anything=1)
    base_qs.update(anything=1)

    # Built-in Django models work cleanly.
    User(username="alice", is_active=True)
    User(usernam="alice")  # E: Unexpected keyword argument `usernam` for model `User`
    ContentType(id=1, app_label="auth", model="user")
    Permission(name="Can view", content_type_id=1, codename="view")
"#,
);

django_testcase!(
    test_model_keyword_proxy_classmethod_type_and_big_autofield,
    r#"
from django.db import models

class BaseItem(models.Model):
    id = models.BigAutoField(primary_key=True)
    name = models.CharField(max_length=100)

    @classmethod
    def make(cls) -> "BaseItem":
        cls(name="ok")
        return cls(nam="bad")  # E: Unexpected keyword argument `nam` for model `BaseItem`

class ProxyItem(BaseItem):
    class Meta:
        proxy = True

def f(item_cls: type[BaseItem]) -> None:
    BaseItem(id=None, name="ok")
    BaseItem(pk=None, name="ok")
    BaseItem(id=[])  # E: Argument `list[@_]` is not assignable to parameter `id`

    item_cls(name="ok")
    item_cls(nam="bad")  # E: Unexpected keyword argument `nam` for model `BaseItem`

    ProxyItem(name="ok")
    ProxyItem(baseitem_ptr=BaseItem())  # E: Unexpected keyword argument `baseitem_ptr` for model `ProxyItem`
"#,
);

testcase!(
    test_model_keyword_cross_module,
    {
        let mut env = django_env();
        env.add(
            "models_mod",
            r#"
from django.db import models

class AbstractBase(models.Model):
    base_name = models.CharField(max_length=100)

    class Meta:
        abstract = True

class Author(AbstractBase):
    name = models.CharField(max_length=100)
    age = models.IntegerField()
"#,
        );
        env
    },
    r#"
from models_mod import Author

Author(base_name="b", name="Alice", age=30)
Author(nam="x")  # E: Unexpected keyword argument `nam` for model `Author`\n  Did you mean `name`?
Author(abstractbase_ptr=1)  # E: Unexpected keyword argument `abstractbase_ptr` for model `Author`
Author.objects.create(age=[])  # E: Argument `list[@_]` is not assignable to parameter `age`
Author.objects.update(nam="x")  # E: Unexpected keyword argument `nam` for model `Author`
Author.objects.get_or_create(name="x", defaults={"nam": "y"})  # E: Unexpected field `nam` for model `Author`
"#,
);

fn pep696_django_stubs_env() -> TestEnv {
    let mut env = TestEnv::new();
    env.add("django", "");
    env.add("django.db", "import django.db.models as models");
    env.add(
        "django.db.models.expressions",
        r#"
class Combinable: ...
class BaseExpression: ...
class F(Combinable):
    def __init__(self, name: str) -> None: ...
"#,
    );
    env.add(
        "django.db.models.manager",
        r#"
from collections.abc import Mapping
from typing import Any, Generic, TypeVar
from django.db.models.base import Model

_T = TypeVar("_T", bound=Model, covariant=True)

class BaseManager(Generic[_T]): ...

class Manager(BaseManager[_T]):
    def create(self, **kwargs: Any) -> _T: ...
    def update(self, **kwargs: Any) -> int: ...
    def get_or_create(self, defaults: Mapping[str, Any] | None = None, **kwargs: Any) -> tuple[_T, bool]: ...
"#,
    );
    env.add(
        "django.db.models.base",
        r#"
from typing import Any, ClassVar
from typing_extensions import Self
from django.db.models.manager import Manager

class Model:
    objects: ClassVar[Manager[Self]]
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
"#,
    );
    env.add_with_path(
        "django.db.models.fields",
        "django/db/models/fields.pyi",
        r#"
from typing import Any, Generic, Literal, overload
from typing_extensions import TypeVar
from django.db.models.expressions import Combinable

_ST_contra = TypeVar("_ST_contra", contravariant=True, default=Any)
_GT_co = TypeVar("_GT_co", covariant=True, default=Any)
_ST_Char_contra = TypeVar("_ST_Char_contra", contravariant=True, default=str | int)
_GT_Char_co = TypeVar("_GT_Char_co", covariant=True, default=str)
_ST_Int_contra = TypeVar("_ST_Int_contra", contravariant=True, default=float | int | str)
_GT_Int_co = TypeVar("_GT_Int_co", covariant=True, default=int)
_ST_Auto_contra = TypeVar("_ST_Auto_contra", contravariant=True, default=int | str | None)
_GT_Auto_co = TypeVar("_GT_Auto_co", covariant=True, default=int)

class Field(Generic[_ST_contra, _GT_co]):
    def __set__(self, instance: object, value: _ST_contra | Combinable) -> None: ...
    def __get__(self, instance: Any, owner: Any) -> _GT_co: ...

class CharField(Field[_ST_Char_contra, _GT_Char_co]):
    @overload
    def __init__(self, *, max_length: int | None = None, null: Literal[False] = False) -> None: ...
    @overload
    def __init__(self: CharField[str | int | None, str | None], *, max_length: int | None = None, null: Literal[True]) -> None: ...

class IntegerField(Field[_ST_Int_contra, _GT_Int_co]):
    @overload
    def __init__(self, *, null: Literal[False] = False) -> None: ...
    @overload
    def __init__(self: IntegerField[float | int | str | None, int | None], *, null: Literal[True]) -> None: ...

class AutoFieldMixin: ...
class AutoField(AutoFieldMixin, IntegerField[_ST_Auto_contra, _GT_Auto_co]): ...  # type: ignore[misc]
"#,
    );
    env.add(
        "django.db.models",
        r#"
from django.db.models.base import Model
from django.db.models.expressions import F
from django.db.models.fields import AutoField, CharField, Field, IntegerField
from django.db.models.manager import Manager
"#,
    );
    env
}

// django-stubs 6.1.3+ types fields via PEP 696 TypeVar defaults on Field[_ST, _GT]
// and Field.__set__, without _pyi_private_get_type / _pyi_private_set_type markers.
testcase!(
    test_model_keyword_pep696_django_stubs,
    pep696_django_stubs_env(),
    r#"
from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)
    bio = models.CharField(max_length=200, null=True)
    age = models.IntegerField()

def f() -> None:
    Author(name="Alice", bio=None, age=30)
    Author(id=1, pk=None)
    Author.objects.create(name="Alice", age=models.F("age"))
    Author.objects.update(name="Bob", age=models.F("age"))
    Author.objects.get_or_create(name="Alice", defaults={"bio": None, "age": 30})

    Author(nam="x")  # E: Unexpected keyword argument `nam` for model `Author`\n  Did you mean `name`?
    Author.objects.create(nam="x")  # E: Unexpected keyword argument `nam` for model `Author`
    Author.objects.update(nam="x")  # E: Unexpected keyword argument `nam` for model `Author`
    Author.objects.get_or_create(name="x", defaults={"nam": "y"})  # E: Unexpected field `nam` for model `Author`

    Author(name=None)  # E: Argument `None` is not assignable to parameter `name`
    Author(age=[])  # E: Argument `list[@_]` is not assignable to parameter `age`
    Author.objects.create(age=[])  # E: Argument `list[@_]` is not assignable to parameter `age`
    Author.objects.update(age=[])  # E: Argument `list[@_]` is not assignable to parameter `age`
"#,
);

fn untyped_django_env() -> TestEnv {
    let mut env = TestEnv::new();
    env.add("django", "");
    env.add("django.db", "import django.db.models as models");
    env.add(
        "django.db.models.base",
        r#"
from typing import Any

class Model:
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
"#,
    );
    env.add(
        "django.db.models.fields",
        r#"
class Field:
    def __init__(self, *args, **kwargs): ...

class CharField(Field): ...
"#,
    );
    env.add(
        "django.db.models",
        r#"
from django.db.models.base import Model
from django.db.models.fields import CharField, Field
"#,
    );
    env
}

testcase!(
    test_model_keyword_untyped_django_fields,
    untyped_django_env(),
    r#"
from django.db import models

class Author(models.Model):
    name = models.CharField(max_length=100)

Author(name="Alice")
Author(nam="Alice")  # E: Unexpected keyword argument `nam` for model `Author`
"#,
);
